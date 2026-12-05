"""The rollout servers' speculative draft on the trainer's side: the draft a run names, resolved and checked against
the served family, and the online EAGLE-3 head, stepped after each policy step and pushed after every
``rollout_draft_push_every``-th policy push; under ``rollout_draft_overlap`` trained on a worker thread while the
trainer waits on its rollouts (:meth:`OnlineDraft.launch`, :meth:`OnlineDraft.finish`)."""

from __future__ import annotations

import logging
import threading
import time

import torch
import torch.distributed as dist
from transformers import TrainerCallback

from halo.configs.grpo import RolloutDraftArguments
from halo.models.draft.eagle3_head import default_tap_layers, load_eagle3_head
from halo.models.draft.engine_config import DraftRequest, reject_unservable_draft
from halo.models.draft.online_term import DraftForwardTerm
from halo.models.introspection.config_access import text_config
from halo.runtime.consensus import barrier_on_exit
from halo.trainers.grpo.rollout.weight_push import WeightSyncSender

logger = logging.getLogger(__name__)

# The logged keys of the online draft, per optimizer step over the world.
DRAFT_CE_KEY = "draft/ce"
DRAFT_TOP1_KEY = "draft/top1"
DRAFT_POSITIONS_KEY = "draft/scored_positions"
# Host seconds the overlap's finish waited on the worker and spent reducing and applying, on the step's critical path.
DRAFT_FINISH_KEY = "draft/finish_s"


def resolve_rollout_draft(args: RolloutDraftArguments, model_config, parallelism_config) -> DraftRequest | None:
    """The draft ``args`` names for ``model_config``'s servers, refused where the family cannot serve it or the online
    head cannot read the trainer's layout; ``None`` with no draft named."""
    request = args.build_draft_request()
    if request is None:
        return None
    reject_unservable_draft(request, model_config)
    if args.rollout_draft_online and (
        parallelism_config.is_tp_mode or parallelism_config.is_cp_mode or parallelism_config.is_pp_mode
    ):
        raise ValueError(
            "rollout_draft_online reads each rank's whole rows off its own forward, and tensor, context and pipeline "
            "parallelism split a row's hidden states across ranks. Train under FSDP2, EP or ETP, or set "
            "rollout_draft_online: false."
        )
    return request


class OnlineDraft:
    """A replica of the head on every rank, trained by :class:`DraftForwardTerm` and stepped together, so every rank
    holds the same head and the forwarding rank pushes its own."""

    def __init__(self, model: torch.nn.Module, args: RolloutDraftArguments):
        self.overlap = args.rollout_draft_overlap
        self._push_every = args.rollout_draft_push_every
        text = text_config(model.config)
        self.head, _ = load_eagle3_head(
            args.rollout_draft_model, args.rollout_draft_revision, target_vocab=text.vocab_size
        )
        # The policy's own device: the taps live there, and NCCL reduces the head's gradients on it.
        device = next(model.parameters()).device
        self.head.to(device)
        taps = self.head.tap_layers or default_tap_layers(text.num_hidden_layers)
        self.term = DraftForwardTerm(
            model, self.head, taps, chain_steps=args.rollout_draft_ttt_steps, deferred=self.overlap
        )
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=args.rollout_draft_learning_rate)
        self._device = device
        # The worker thread training a launched update, joined and applied by finish(), and what it raised.
        self._launched: threading.Thread | None = None
        self._worker_error: BaseException | None = None
        # Metrics of an update a push applied, logged at the next step end.
        self._metrics_carry: dict[str, float] = {}

    def _reduce(self) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """COLLECTIVE. The head's flat gradients and the window's sums, all-reduced over the world (no host sync)."""
        sums = torch.stack(self.term.take_sums(self._device))
        grads = [param.grad if param.grad is not None else torch.zeros_like(param) for param in self.head.parameters()]
        flat = None
        if dist.is_initialized() and dist.get_world_size() > 1:
            # One flat copy for one all-reduce; a single rank keeps the gradients where they are.
            flat = torch.cat([grad.reshape(-1) for grad in grads])
            dist.all_reduce(flat)
            dist.all_reduce(sums)
        return flat, grads, sums

    def step(self) -> dict[str, float]:
        """COLLECTIVE. Averages the head's gradients over every position the chain's first step scored in the world,
        steps it, and returns the chain's weighted cross-entropy per position and the first step's top-1 agreement
        with the sampled tokens."""
        return self._apply(*self._reduce())

    def launch(self) -> None:
        """(Overlap only.) Release the captures held since the last launch to a worker thread that trains the head on
        them; returns at once, so the rollout request leaves without waiting on the head's host or device time. No
        collective: the reduction waits for :meth:`finish`. A no-op with nothing held or an update still unapplied.
        The kernels go to the trainer's own stream, not a side stream: memory a side stream frees stays cached for it
        alone, which the loss forward cannot reuse (it ran out of memory so)."""
        if not self.overlap or self._launched is not None or not self.term.queued:
            return
        queue, device = self.term.take_queued(), self._device

        def train() -> None:
            try:
                if device.type == "cuda":
                    torch.cuda.set_device(device)  # the current device is per thread
                self.term.run_queued(queue)
            except BaseException as error:  # re-raised by finish() on the main thread
                self._worker_error = error

        self._launched = threading.Thread(target=train, name="online-draft-launch", daemon=True)
        self._launched.start()

    def finish(self) -> dict[str, float]:
        """COLLECTIVE (overlap only). Join the launched training, reduce and apply its update and free its gradients;
        its metrics wait for the next step end. Empty metrics when nothing was launched."""
        metrics: dict[str, float] = {}
        if self._launched is not None:
            start = time.perf_counter()
            self._launched.join()
            self._launched = None
            if (error := self._worker_error) is not None:
                self._worker_error = None
                raise RuntimeError("the online draft head's training failed on its worker thread") from error
            metrics = self._apply(*self._reduce())
            metrics[DRAFT_FINISH_KEY] = time.perf_counter() - start
            self._metrics_carry.update(metrics)
        return metrics

    def _apply(self, flat: torch.Tensor | None, grads: list[torch.Tensor], sums: torch.Tensor) -> dict[str, float]:
        loss_sum, top1_sum, positions = sums.tolist()
        if positions == 0:
            self.optimizer.zero_grad(set_to_none=True)
            return {}
        offset = 0
        for param, grad in zip(self.head.parameters(), grads, strict=True):
            reduced = grad if flat is None else flat[offset : offset + grad.numel()].view_as(param)
            param.grad = reduced.div_(positions)
            offset += grad.numel()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return {
            DRAFT_CE_KEY: loss_sum / positions,
            DRAFT_TOP1_KEY: top1_sum / positions,
            DRAFT_POSITIONS_KEY: positions,
        }

    def push(self, sender: WeightSyncSender | None, step: int) -> None:
        """COLLECTIVE. The forwarding rank (``sender`` set) loads the head into every server's draft model in a session
        of its own; a failure raises on every rank. Only every ``rollout_draft_push_every``-th call pushes (step 0's
        does). Under overlap a launched update is applied first, so the push carries every finished step."""
        if step % self._push_every:
            return
        if self.overlap:
            self.finish()
        with barrier_on_exit(f"Draft push at step {step}"):
            if sender is None:
                return
            sender.select_session_target(True)
            try:
                sender.scope_co_load_groups(name for name, _ in self.head.named_modules())
                for name, tensor in self.head.named_engine_tensors():
                    sender.update_named_param(name, tensor, owned=True)
                sender.finish_weight_update()
            except BaseException:
                sender.abort_weight_update()
                raise
            finally:
                sender.select_session_target(False)

    def build_callback(self, metrics: dict[str, list]) -> TrainerCallback:
        """Steps the head after each policy step, appending its metrics to ``metrics`` (the trainer's train log)."""
        draft = self

        class _StepDraft(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if draft.overlap:
                    draft.finish()  # a no-op after the rollout's own finish
                    stepped, draft._metrics_carry = draft._metrics_carry, {}
                    draft.term.hold_pending()
                else:
                    stepped = draft.step()
                for key, value in stepped.items():
                    metrics.setdefault(key, []).append(value)

        return _StepDraft()
