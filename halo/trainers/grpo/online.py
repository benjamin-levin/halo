"""Online GRPO under EP / TP / ETP (no CP or PP). Server-mode vLLM runs through ``TrlVLLMClient``; vLLM is not
installed in the training environment (ABI-incompatible extensions, older transformers than the image)."""

import collections
import contextlib
import copy
import fractions
import logging
import math
import threading
import time
import types
from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist
import trl.generation.vllm_client as _trl_vllm_client
import trl.generation.vllm_generation as _trl_vllm_generation
from torch.distributed.tensor import DTensor
from trl import GRPOTrainer

from halo.configs.grpo import EarlyStopConfig, RLRRConfig
from halo.diagnostics.phase_timers import Phase
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.environments.rollout_config import VLLM_BACKEND
from halo.runtime.ranks import is_global_main_process
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth
from halo.trainers.grpo.early_stop import SAMPLING_LOGP_GAP_KEY, build_early_stop_callback
from halo.trainers.grpo.grpo_rules import (
    reject_conflicting_advantage_hooks,
    reject_tool_calling_loop,
    reject_unshared_rollout_func,
    require_vllm_server_mode,
)
from halo.trainers.grpo.logprob_scoring import ChunkedGRPOLogprobsMixin, ProtectedTokenEntropyMixin
from halo.trainers.grpo.loss_forward_seam import LOSS_FORWARD_KNOB
from halo.trainers.grpo.objective.advantages import (
    degenerate_group_mask,
    group_relative_advantages,
    maxrl_zero_mean_groups,
)
from halo.trainers.grpo.objective.logratio import KL_CLAMP_FRAC_KEY, clamp_ref_logps, kl_clamp_counts
from halo.trainers.grpo.objective.loss_inputs import (
    DEGENERATE_GROUP_FRAC_KEY,
    MAXRL_ZERO_MEAN_GROUP_FRAC_KEY,
    gathered_num_items,
    narrow_loss_masks,
    record_token_mass,
)
from halo.trainers.grpo.objective.relative_rewards import rlrr_advantages_grouped
from halo.trainers.grpo.on_policy import GenerationRoundMixin, OnPolicyGRPOInitMixin
from halo.trainers.grpo.online_loss_forward import OnlineLossForwardMixin
from halo.trainers.grpo.phase_timing import PhaseTimedMixin
from halo.trainers.grpo.rollout.async_ratio import AsyncRatioController, AsyncRatioSettings, is_auto
from halo.trainers.grpo.rollout.completions_logging import DecoupledCompletionsLogMixin
from halo.trainers.grpo.rollout.draft_sync import OnlineDraft
from halo.trainers.grpo.rollout.push_parity import verify_first_push_parity
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.trainers.grpo.rollout.weight_push import sync_trainer_weights
from halo.trainers.grpo.rounds.packed_rounds import PackedRoundMixin
from halo.trainers.grpo.rounds.packed_rules import PACKED_KNOB
from halo.trainers.grpo.rounds.rank_balance import RankBalancedRoundMixin
from halo.trainers.grpo.rounds.row_order import reject_trainer_refusal
from halo.trainers.grpo.row_span_stash import RowSpanStashMixin
from halo.trainers.metrics.token_metrics import effective_loss_mask
from halo.trainers.metrics.world_metrics import world_sums

logger = logging.getLogger(__name__)


def prefetches_after(boundary: int, ratio: float) -> bool:
    """(rollout_draft_async_ratio.) Whether the round after round ``boundary`` (counted from 0) is requested early, while
    round ``boundary`` trains, rather than at the start of its own step: ``floor((b+1)r) > floor(br)``, so any ``n``
    boundaries from the first hold ``floor(nr)`` early ones, evenly spread. Exact rational arithmetic, no RNG: every rank
    reads the same schedule from the same round count."""
    if ratio >= 1:
        return True
    r = fractions.Fraction(ratio).limit_denominator(1 << 20)
    return math.floor((boundary + 1) * r) > math.floor(boundary * r)


class LookaheadLoader:
    """The train loader, able to show the generation batch after the current one, so a prefetch can request the next step's
    own batch. The batches arrive in the order the loader makes them; each repeats ``group`` times in a row."""

    def __init__(self, loader, group: int):
        self._loader, self._group = loader, group
        self._it = None
        self._ahead: collections.deque = collections.deque()
        self._yielded = 0

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        self._it, self._yielded = iter(self._loader), 0
        self._ahead.clear()
        return self

    def __next__(self):
        item = self._ahead.popleft() if self._ahead else next(self._it)
        self._yielded += 1
        return item

    def next_group_head(self):
        """The first batch of the group after the one being consumed, or ``None`` at the end of the loader."""
        index = self._group - 1 - (self._yielded - 1) % self._group
        while len(self._ahead) <= index:
            try:
                self._ahead.append(next(self._it))
            except StopIteration:
                return None
        return self._ahead[index]


class DistributedOnlineGRPOTrainer(
    OnPolicyGRPOInitMixin,
    PackedRoundMixin,
    RankBalancedRoundMixin,
    GenerationRoundMixin,
    OnlineLossForwardMixin,
    PhaseTimedMixin,
    ProtectedTokenEntropyMixin,
    ChunkedGRPOLogprobsMixin,
    RowSpanStashMixin,
    DecoupledCompletionsLogMixin,
    DistributedTrainerMixin,
    GRPOTrainer,
):
    PP_REFUSAL = (
        "the vLLM weight sync gathers and sends the model's full named_parameters() from one "
        "rank-set in a fixed collective order, but under PP no rank holds all the layers, so the "
        "sync needs per-stage gathers assembled across stages; the rollout phase also forwards the "
        "TRAINING model outside compute_loss (old / reference per-token log-probs), which would have "
        "to run as a forward-only pass across the whole pipeline. The per-microbatch update itself "
        "is a single forward over precomputed advantages and reference log-probs, so the loss is not "
        "the blocker"
    )
    # TRL's server-mode generation is vLLM-only, so the engine the weight-sync gate reads is fixed here.
    _rollout_backend = VLLM_BACKEND
    # Whether the first weight push has been checked against the trainer's own log-probs (``verify_first_push_parity``).
    first_push_verified: bool = False
    # MaxRL advantages; off unless ``_adopt_advantage_hooks`` reads ``use_maxrl``.
    _use_maxrl: bool = False
    # The head trained from the policy's forward and pushed after each policy push; ``None`` with no online draft.
    _online_draft: OnlineDraft | None = None
    # rollout_draft_prefetch: the round in flight on the servers (its generation batch and its request thread), and
    # the weights of the policy that samples it (this rank's shard; the thread runs on the main process alone).
    _prefetch: bool = False
    _prefetch_prompt_ids: list | None = None
    _lookahead_loader: "LookaheadLoader | None" = None
    _prefetch_job: tuple[threading.Thread | None, dict] | None = None
    _behavior_weights: list[torch.Tensor] | None = None
    _behavior_live: bool = False
    _prefetch_offload: bool = False
    # rollout_draft_async_ratio, and the rounds taken so far (its schedule's position). Under ``auto`` the controller
    # sets the ratio, and whether the round being trained was requested early (its drift is the controller's signal).
    _prefetch_async_ratio: float | str = 1.0
    _prefetch_rounds: int = 0
    _async_control: AsyncRatioController | None = None
    _round_early: bool = False
    _policy_pushes: int = 0

    def __init__(self, *args, **kwargs):
        self._use_chunked_grpo_logprobs = kwargs.pop("use_chunked_grpo_logprobs", False)
        self._log_phase_times = kwargs.pop("log_phase_times", False)
        self._packed_microbatch_tokens = kwargs.pop("packed_microbatch_tokens", None)
        self._rollout_weight_precision = kwargs.pop("rollout_weight_precision", "bf16")
        self._balances_rank_tokens = kwargs.pop("balance_rank_tokens", False)
        self._requests_loss_forward_weights = kwargs.pop(LOSS_FORWARD_KNOB, False)
        self._online_draft = kwargs.pop("online_draft", None)
        self._prefetch = kwargs.pop("prefetch", False)
        self._prefetch_offload = kwargs.pop("prefetch_offload", False)
        self._prefetch_async_ratio = kwargs.pop("prefetch_async_ratio", 1.0)
        async_settings = kwargs.pop("prefetch_async_settings", None) or AsyncRatioSettings()
        if is_auto(self._prefetch_async_ratio):
            self._async_control = AsyncRatioController(async_settings)
        training_args, kwargs = self._begin_on_policy_init(args, kwargs)
        if self._packed_microbatch_tokens is not None:
            reject_trainer_refusal(type(self), self.PACKED_ROWS_REFUSAL, PACKED_KNOB)
        grpo_args = require_vllm_server_mode(training_args)
        reject_tool_calling_loop(args, kwargs)
        reject_unshared_rollout_func(self.parallelism_config, args, kwargs)
        self._adopt_advantage_hooks(kwargs)
        self._reject_conflicting_advantage_hooks(grpo_args)
        # Built before TRL's ctor opens the NCCL group to the rollout server, so a refused condition costs nothing.
        early_stop = build_early_stop_callback(
            kwargs.pop("early_stop", EarlyStopConfig()),
            gap_key=SAMPLING_LOGP_GAP_KEY,
            gap_logged=grpo_args.vllm_importance_sampling_correction,
        )

        self._last_rewards_per_func: torch.Tensor | None = None

        with self._installing_trl_vllm_client(), self._supplying_kl_reference():
            super().__init__(*args, **kwargs)
        if early_stop is not None:
            self.add_callback(early_stop)
        if self._online_draft is not None:
            self.add_callback(self._online_draft.build_callback(self._metrics["train"]))

        if self._rlrr_config is not None and is_global_main_process():
            logger.info("RLRR relative-reward shaping enabled (mode=%s)", self._rlrr_config.mode)

        # The k3 tail clamp engages only when TRL's recompute gate produces old_per_token_logps.
        recompute_gate = self._misaligned_accumulation or (self.use_vllm and self.vllm_importance_sampling_correction)
        if self.beta != 0.0 and not recompute_gate and is_global_main_process():
            logger.warning(
                "beta=%s without the old-logps recompute (vllm_importance_sampling_correction off, "
                "aligned accumulation): the k3 KL tail clamp cannot engage — a single suppressed "
                "token can dominate the KL gradient. Enable the vLLM IS correction to restore it.",
                self.beta,
            )

        self.pad_token_id = self._tokenizer.pad_token_id
        self._finish_on_policy_init()
        self._configure_phase_timers()
        self._configure_row_span_stash()
        self._configure_packed_microbatches()
        self._configure_rank_balance()
        self._configure_loss_forward_weights()
        self._refuse_unservable_prefetch()

    def _refuse_unservable_prefetch(self) -> None:
        config = self.parallelism_config
        if self._prefetch and (
            self._skips_logprob_pass or config.is_tp_mode or config.is_expert_tp_mode or config.is_cp_mode
        ):
            raise ValueError(
                "rollout_draft_prefetch scores each round under the policy that sampled it in TRL's old-policy pass, "
                "each rank swapping its own FSDP2 / EP shard and taking its own slice of the round: set "
                f"{LOSS_FORWARD_KNOB}: false, and run without TP, expert TP or CP, whose ranks share a slice."
            )
        if self._prefetch and self._async_control is not None and not self.vllm_importance_sampling_correction:
            raise ValueError(
                "rollout_draft_async_ratio: auto scales its drift budget by the trainer-engine log-prob gap, which TRL "
                "logs only under vllm_importance_sampling_correction: enable it, or set a fixed ratio."
            )

    @staticmethod
    def sums_sequence_logratio(grpo_args) -> bool:
        """Whether TRL's vLLM IS correction sums per-token log-ratios over each sequence (``sequence_*`` modes, or
        ``vespo``), the consumer the sampler-logprob preflight gates a nucleus-renormalized reference against."""
        if not grpo_args.vllm_importance_sampling_correction:
            return False
        return grpo_args.loss_type == "vespo" or grpo_args.vllm_importance_sampling_mode.startswith("sequence")

    def _adopt_advantage_hooks(self, kwargs: dict[str, Any]) -> None:
        """Pop the advantage-hook kwargs TRL's explicit signature would reject."""
        self._rlrr_config: RLRRConfig | None = kwargs.pop("rlrr_config", None)
        self._drop_degenerate_groups: bool = kwargs.pop("drop_degenerate_groups", False)
        self._scale_rewards_std_floor: float = kwargs.pop("scale_rewards_std_floor", 0.0)
        self._use_maxrl: bool = kwargs.pop("use_maxrl", False)
        self._balance_token_mass: bool = kwargs.pop("balance_token_mass", False)

    def _reject_conflicting_advantage_hooks(self, grpo_args) -> None:
        """The adopted hooks' refusals, each from this trainer's own field, so a hook left out of the call is
        accepted beside the one it conflicts with."""
        reject_conflicting_advantage_hooks(
            grpo_args,
            self._rlrr_config,
            std_floor=self._scale_rewards_std_floor,
            drop_degenerate_groups=self._drop_degenerate_groups,
            balance_token_mass=self._balance_token_mass,
            recomputes_from_gathered_rewards=self._recomputes_from_gathered_rewards,
            use_maxrl=self._use_maxrl,
        )

    @staticmethod
    @contextlib.contextmanager
    def _installing_trl_vllm_client() -> Iterator[None]:
        """Force TRL's ``is_vllm_available`` True during TRL's ctor, since vLLM is not installed here; server mode, the
        only shape TRL builds that client for, is required first."""
        originals = (
            _trl_vllm_generation.is_vllm_available,
            _trl_vllm_client.is_vllm_available,
            _trl_vllm_generation.VLLMClient,
        )
        _trl_vllm_generation.is_vllm_available = _trl_vllm_client.is_vllm_available = lambda: True
        _trl_vllm_generation.VLLMClient = TrlVLLMClient
        try:
            yield
        finally:
            (
                _trl_vllm_generation.is_vllm_available,
                _trl_vllm_client.is_vllm_available,
                _trl_vllm_generation.VLLMClient,
            ) = originals

    def _loss_logits_width(self) -> LogitsWidth | None:
        """TRL keeps one logit past the completion for the next-token shift."""
        if self.max_completion_length is None:
            return None
        return LogitsWidth(self.max_completion_length + 1, "max_completion_length")

    def _install_weight_sync(self) -> None:
        """TRL unfolds DTensors only under ``is_fsdp_enabled``, which the toolkit's ``fully_shard`` under accelerate
        MULTI_GPU never sets, so it would forward them verbatim and deadlock against the trainer-vLLM NCCL group."""
        if getattr(self, "vllm_generation", None) is None:
            raise RuntimeError(
                "TRL built no vllm_generation for this trainer, so the distributed-aware weight sync "
                "cannot be installed and every rollout would be generated by an engine that never "
                "receives the trained weights. Server-mode vLLM is required (use_vllm=True, "
                "vllm_mode='server') — check vllm_server_host/vllm_server_port reach a running server."
            )

        self.vllm_generation.sync_weights = types.MethodType(type(self)._distributed_sync_weights, self)
        config = self.parallelism_config
        if is_global_main_process():
            logger.info(
                "Installed distributed-aware vLLM weight sync "
                f"(ep={config.has_ep_group}, tp={config.is_tp_mode}, "
                f"expert_tp={config.is_expert_tp_mode})"
            )

    def _distributed_sync_weights(self) -> None:
        """COLLECTIVE. The client TRL holds on ``vllm_generation`` forwards from the main process."""
        client = self.vllm_generation.vllm_client if self.accelerator.is_main_process else None
        with self.unbinned_scoring():
            with self._phase_timers.span(Phase.SYNC, "host"):
                sync_trainer_weights(self, client, precision=self._rollout_weight_precision)
                if self._online_draft is not None:
                    self._online_draft.push(client, self._draft_push_count())
            verify_first_push_parity(self, client)
        if self._online_draft is not None:
            # Under rollout_draft_overlap: the head's training on the last step's taps, queued after the pushes (a push
            # waits for nothing then) and just before TRL's blocking rollout request, so it runs while servers generate.
            self._online_draft.launch()

    def _draft_push_count(self) -> int:
        """The count the online head's ``rollout_draft_push_every`` gate reads: the global step, or under
        rollout_draft_async_ratio below 1, the policy pushes so far, as a step whose early-received round precedes an
        on-policy one pushes nothing (at 0.5 every even step), which would starve a gate on the step."""
        count, self._policy_pushes = self._policy_pushes, self._policy_pushes + 1
        if self._prefetch and (self._async_control is not None or self._prefetch_async_ratio < 1):
            return count
        return self.state.global_step

    def _generate_single_turn(self, *args, **kwargs):
        """TRL slices the result by ``process_index``, so TP ranks land on different completions and deadlock at the
        first all-reduce in ``model.forward``; broadcast from the TP leader."""
        with self._phase_timers.span(Phase.ROLLOUT, "host"):
            if self._prefetch and self.model.training:
                result = self._take_prefetched_round(args[0], args[3])
            else:
                # TRL syncs the weights here (``_distributed_sync_weights``, which launches the online head's update)
                # and then blocks on the servers.
                result = super()._generate_single_turn(*args, **kwargs)
            if self._online_draft is not None:
                # The launched update is done by now; apply it and free its gradients before the loss forward.
                self._online_draft.finish()
        return self._broadcast_object_from_tp_leader(result)

    def _take_prefetched_round(self, prompt_ids: list[list[int]], num_generations: int) -> tuple[list, list]:
        """(rollout_draft_prefetch.) The round in flight, waited for; then, at that round boundary, push this step's
        weights and request the next round, so each round is sampled whole by one policy version. Each rank takes
        its own slice, as TRL's synchronous generate does. Under TRL's old-policy pass the trainer holds the sampling
        policy's weights; ``_restore_current_weights`` undoes that.

        Under rollout_draft_async_ratio below 1, a round boundary off the schedule requests nothing early: the next
        step rolls its own batch out (the cold path) by the weights it trains, so it needs no swap, and the next round
        it requests early is sampled by those same weights, which the behaviour copy is refreshed to. Under ``auto`` the
        controller decides each boundary instead of the fixed schedule."""
        ahead = self._next_round_early()
        self._prefetch_rounds += 1
        cold = self._prefetch_job is None
        self._round_early = not cold
        if cold:  # the first step, or an on-policy one, rolls its own batch out, once
            self._launch_round(prompt_ids, num_generations)
            if ahead:  # the round requested early below is sampled by these weights too
                self._keep_behavior_weights()
        elif self._prefetch_prompt_ids != prompt_ids:
            raise RuntimeError(
                "the prefetched round is not the batch this step trains: the data loader did not repeat"
            )
        start = time.perf_counter()
        completions, logprobs, seconds = self._receive_round()
        self._metrics["train"]["prefetch/wait_s"].append(time.perf_counter() - start)
        self._metrics["train"]["prefetch/rollout_s"].append(seconds)
        self._metrics["train"]["prefetch/async"].append(0.0 if cold else 1.0)
        if ahead:
            upcoming = self._lookahead_loader.next_group_head()  # the next step's own batch; None after the last
            if upcoming is not None:
                upcoming = self._tokenize_prompts(copy.deepcopy([row["prompt"] for row in upcoming]))[0]
            self._launch_round(upcoming, num_generations)
        if not cold:
            with torch.no_grad():
                for live, behavior in zip(self._trainable_parameters(), self._behavior_weights, strict=True):
                    current = live.clone()
                    live.copy_(behavior)
                    behavior.copy_(current)
            self._behavior_live = True
        first = self.accelerator.process_index * len(prompt_ids)
        return completions[first : first + len(prompt_ids)], logprobs[first : first + len(prompt_ids)]

    def _next_round_early(self) -> bool:
        """Whether the round after this one is requested early: the fixed ratio's schedule, or under ``auto``
        (COLLECTIVE) the controller's decision on every rank's measurements since the last boundary, gathered in rank
        order so each rank sums the same numbers the same way and takes the same branch."""
        control = self._async_control
        if control is None:
            return prefetches_after(self._prefetch_rounds, self._prefetch_async_ratio)
        local = control.take_pending()
        every = [local]
        if self.accelerator.num_processes > 1:
            every = [None] * self.accelerator.num_processes
            dist.all_gather_object(every, local)
        ahead = control.step(every)
        self._metrics["train"]["prefetch/async_ratio"].append(control.ratio)
        if control.budget_nats is not None:
            self._metrics["train"]["prefetch/drift_budget"].append(control.budget_nats)
        return ahead

    def _receive_round(self) -> tuple[list, list, float]:
        """COLLECTIVE. The round in flight, joined on the main process and broadcast to every rank; a failed request
        raises on each."""
        thread, box = self._prefetch_job
        self._prefetch_job = None
        if thread is not None:
            thread.join()
        output = box.get("output")
        payload = [None if output is None else (output["completion_ids"], output["logprobs"], box["seconds"])]
        if self.accelerator.num_processes > 1:
            dist.broadcast_object_list(payload, src=0)
        if payload[0] is None:
            raise RuntimeError("the prefetched rollout request failed") from box.get("error")
        completions, logprobs, seconds = payload[0]
        return completions, [[lp[0] for lp in row] for row in logprobs], seconds

    def get_train_dataloader(self):
        loader = super().get_train_dataloader()
        if not self._prefetch:
            return loader
        # TRL repeats each generation batch this many consecutive times, once per micro-step.
        self._lookahead_loader = LookaheadLoader(loader, self.args.steps_per_generation * self.num_iterations)
        return self._lookahead_loader

    def _trainable_parameters(self) -> list[torch.Tensor]:
        """This rank's own shard of each trained parameter (frozen ones, a LoRA base, never differ between versions):
        its FSDP2 DTensor's local shard, or its EP experts, so a swap moves no data between ranks. The FSDP2 modules
        are resharded first: a forward under ``fsdp_reshard_after_forward: false`` leaves transient unsharded params
        registered, which a copy would write into and the next unshard discard, keeping the scoring weights."""
        reshard_fsdp2_modules(self.model)
        params = (param.detach() for param in self.model.parameters() if param.requires_grad)
        return [param.to_local() if isinstance(param, DTensor) else param for param in params]

    def _launch_round(self, prompt_ids: list[list[int]] | None, num_generations: int) -> None:
        """COLLECTIVE. Gather every rank's next batch (``None`` past the last), push the weights where the step moved
        on (TRL's own gate), then request the whole round on a thread of the main process: only the HTTP request
        leaves the main thread, so no collective runs beside the trainer's."""
        every = [prompt_ids]
        if self.accelerator.num_processes > 1:
            every = [None] * self.accelerator.num_processes
            dist.all_gather_object(every, prompt_ids)
        if all(ids is None for ids in every):
            return
        if any(ids is None for ids in every):
            raise RuntimeError("rollout_draft_prefetch: the ranks' train loaders ended at different steps")
        if self.state.global_step != self._last_loaded_step:
            self.vllm_generation.sync_weights()
            self._last_loaded_step = self.state.global_step
        self._prefetch_job, self._prefetch_prompt_ids = (None, {}), prompt_ids
        if not self.accelerator.is_main_process:
            return
        gen = self.vllm_generation
        request = {
            "prompts": [ids for rank_ids in every for ids in rank_ids][::num_generations],
            "n": num_generations,
            "repetition_penalty": gen.repetition_penalty,
            "temperature": gen.temperature,
            "top_p": gen.top_p,
            "top_k": gen.top_k,
            "min_p": 0.0 if gen.min_p is None else gen.min_p,
            "max_tokens": gen.max_completion_length,
            "logprobs": gen.logprobs,
            "structured_outputs_regex": gen.structured_outputs_regex,
            "generation_kwargs": gen.generation_kwargs,
        }
        box = self._prefetch_job[1]

        def run() -> None:
            start = time.perf_counter()
            try:
                box["output"] = gen.vllm_client.generate(**request)
            except BaseException as error:  # re-raised on the main thread by _take_prefetched_round
                box["error"] = error
            box["seconds"] = time.perf_counter() - start

        # A daemon thread: a round left unconsumed by an error must not hold the exit.
        thread = threading.Thread(target=run, name="online-grpo-prefetch", daemon=True)
        thread.start()
        self._prefetch_job = (thread, box)

    @torch.no_grad()
    def _keep_behavior_weights(self) -> None:
        """The behaviour copy set to the live weights, made on first use (none is held while no round is requested
        early, as at rollout_draft_async_ratio 0)."""
        if self._behavior_weights is None:
            self._behavior_weights = [
                torch.empty_like(param, device="cpu", pin_memory=torch.cuda.is_available()).copy_(param)
                if self._prefetch_offload
                else param.clone()
                for param in self._trainable_parameters()
            ]
            return
        for live, behavior in zip(self._trainable_parameters(), self._behavior_weights, strict=True):
            behavior.copy_(live)

    @torch.no_grad()
    def _restore_current_weights(self) -> None:
        """Back to the trained weights after the scoring passes; the behaviour copy keeps them, as the round just
        requested is sampled by them. A no-op where no swap happened."""
        if not self._behavior_live:
            return
        self._behavior_live = False
        for live, behavior in zip(self._trainable_parameters(), self._behavior_weights, strict=True):
            live.copy_(behavior)

    _drift_reference: tuple[torch.Tensor, torch.Tensor] | None = None

    def _compute_loss(self, model, inputs):
        """Under prefetch, the round's old log-probs (the sampling policy's) are kept for the loss forward, which
        measures how far the trained policy moved from them."""
        if not (self._prefetch and model.training and "old_per_token_logps" in inputs):
            return super()._compute_loss(model, inputs)
        self._drift_reference = (inputs["old_per_token_logps"], inputs["completion_mask"])
        try:
            return super()._compute_loss(model, inputs)
        finally:
            self._drift_reference = None

    def _get_per_token_logps_and_entropies(self, model, *args, **kwargs):
        """Logs ``prefetch/drift_mean`` and ``prefetch/drift_max``: mean and max of |log pi_now - log pi_sampling| over
        loss tokens, the one-step staleness the PPO ratio corrects (the unswapped drift)."""
        scored = super()._get_per_token_logps_and_entropies(model, *args, **kwargs)
        reference = self._drift_reference
        if reference is not None and kwargs.get("compute_entropy") and torch.is_grad_enabled():
            self._drift_reference = None  # once per micro-batch, whatever else scores with entropy
            self._record_drift(scored[0].detach(), *reference)
        return scored

    def _record_drift(self, now: torch.Tensor, old: torch.Tensor, mask: torch.Tensor) -> None:
        if old.shape != now.shape:
            return
        gap = (now - old).abs().float() * mask
        drift = (gap.sum() / mask.sum().clamp(min=1)).item()
        self._metrics["train"]["prefetch/drift_mean"].append(drift)
        if self._async_control is not None and self._round_early:
            self._async_control.record_drift(drift)
        self._metrics["train"]["prefetch/drift_max"].append(gap.max().item())

    def _calculate_rewards(self, *args, **kwargs):
        """Stash TRL's gathered per-function rewards, so the advantage hooks see the full group set."""
        rewards_per_func = super()._calculate_rewards(*args, **kwargs)
        if self._recomputes_from_gathered_rewards:
            self._last_rewards_per_func = rewards_per_func
        return rewards_per_func

    @property
    def _recomputes_from_gathered_rewards(self) -> bool:
        return (
            self._rlrr_config is not None
            or self._drop_degenerate_groups
            or self._scale_rewards_std_floor > 0
            or self._use_maxrl
        )

    def _generate_and_score_completions(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        """Broadcast the scored tensors across the TP/ETP group, since CPU-side post-processing may diverge. Under
        rollout_draft_prefetch it scores the round requested last step for this very batch (the first step's is rolled
        now) and requests the next batch's, so a step trains on rollouts one policy step stale, scored under the policy
        that sampled them."""
        prefetches = self._prefetch and self.model.training
        gaps = self._metrics["train"].get(SAMPLING_LOGP_GAP_KEY, ()) if prefetches else ()
        gaps_before = len(gaps)
        try:
            with (
                self._phase_timers.span(Phase.BUILD, "host"),
                self._scoring_round_in_bins(),
                self._without_trl_old_pass(),
            ):
                result = super()._generate_and_score_completions(inputs)
        finally:
            if prefetches:
                self._restore_current_weights()
        if prefetches and self._async_control is not None:
            for gap in self._metrics["train"].get(SAMPLING_LOGP_GAP_KEY, ())[gaps_before:]:
                self._async_control.record_gap(gap)

        # Before the TP/ETP broadcast, so the reshaped tensors are what gets broadcast.
        self._apply_rlrr_advantages(result)
        self._apply_std_floor_advantages(result)
        self._apply_maxrl_advantages(result)
        self._apply_degenerate_group_drop(result)
        self._apply_token_mass_balance(result)
        # Consumed: the next generation batch must stash its own rewards, never reuse these.
        self._last_rewards_per_func = None
        # After the drop, so the clamp share reads the loss mask the KL term is averaged on.
        self._clamp_kl_reference(result)
        result |= self._build_privileged_rows(result, inputs)
        if self._balances_rank_tokens and self.model.training:
            result = self._deal_round_across_ranks(result)
            # The scoring passes binned the rows as TRL dealt them.
            self._round_plan = None
        if self._packs_microbatches and self.model.training:
            result = self._lay_out_packed_round(result, self._take_round_plan(result))

        return self._with_row_spans(self._broadcast_tensors_from_tp_leader(result))

    def _build_privileged_rows(
        self, result: dict[str, torch.Tensor | Any], inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor]:
        """Row tensors a subclass adds to the round from ``inputs``, whose rows are still in the order of ``result``'s:
        the deal across ranks and the packed layout that follow reorder both together. A pair of left-padded prompt
        tensors it adds is declared on ``ROUND_PROMPT_ROWS``."""
        return {}

    def _apply_rlrr_advantages(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Replace advantages with RLRR ones, recomputed on the full gathered reward set in TRL's group order. Train
        mode only."""
        if self._rlrr_config is None:
            return
        gathered = self._gathered_rewards()
        if gathered is None:
            return
        rewards, unscorable = gathered

        # Same process order as the rewards, so the length re-ranking sees each group's members.
        local_lengths = result["completion_mask"].sum(dim=1).to(rewards.device)
        full_lengths = self.accelerator.gather(local_lengths)

        # ``valid`` both keeps the unscorable placeholders out of their group's ranking and returns
        # their own advantage as 0, which is TRL's unscorable handling.
        advantages_full = torch.from_numpy(
            rlrr_advantages_grouped(
                rewards.float().cpu().numpy(),
                group_size=self.num_generations,
                config=self._rlrr_config,
                lengths=full_lengths.float().cpu().numpy(),
                valid=(~unscorable).cpu().numpy(),
            )
        )

        self._install_advantages(result, advantages_full, "RLRR")

    def _apply_std_floor_advantages(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Replace advantages with ones whose std divisor honours ``scale_rewards_std_floor``, on the full gathered
        set; TRL divides by a fixed ``std + 1e-4``. Train mode only."""
        if self._scale_rewards_std_floor <= 0:
            return
        gathered = self._gathered_rewards()
        if gathered is None:
            return
        rewards, unscorable = gathered
        advantages_full = group_relative_advantages(
            rewards.float(),
            self.num_generations,
            self.args.scale_rewards,
            valid_mask=~unscorable,
            already_gathered=True,
            std_floor=self._scale_rewards_std_floor,
        )
        advantages_full = advantages_full.masked_fill(unscorable, 0.0)  # match TRL's unscorable handling
        self._install_advantages(result, advantages_full, "scale_rewards_std_floor")

    def _apply_maxrl_advantages(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Replace advantages with MaxRL's, divided by the group mean, on the full gathered set; TRL has no mean
        divisor. Every rank holds the same gathered set, so the non-negative check agrees. Train mode only."""
        if not self._use_maxrl:
            return
        gathered = self._gathered_rewards()
        if gathered is None:
            return
        rewards, unscorable = gathered
        valid = ~unscorable
        advantages_full = group_relative_advantages(
            rewards.float(),
            self.num_generations,
            self.args.scale_rewards,
            valid_mask=valid,
            already_gathered=True,
            normalizer="mean",
        )
        advantages_full = advantages_full.masked_fill(unscorable, 0.0)  # match TRL's unscorable handling
        zero_mean = maxrl_zero_mean_groups(rewards.float(), self.num_generations, valid_mask=valid)
        self._metrics["train"][MAXRL_ZERO_MEAN_GROUP_FRAC_KEY].append(zero_mean.float().mean().item())
        self._install_advantages(result, advantages_full, "use_maxrl")

    def _apply_degenerate_group_drop(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Mask all-equal-reward groups out of the loss: their advantage is 0, but their tokens would inflate the DAPO
        normalizer and dilute the groups that carry signal. Train mode only."""
        if not self._drop_degenerate_groups:
            return
        gathered = self._gathered_rewards()
        if gathered is None:
            return
        rewards, unscorable = gathered
        # Scorable members only: an unscorable placeholder's reward must not hide an all-alike group.
        drop_full = degenerate_group_mask(rewards, self.num_generations, valid_mask=~unscorable)
        drop = self._local_slice(drop_full, result["completion_mask"].shape[0])
        self._metrics["train"][DEGENERATE_GROUP_FRAC_KEY].append(drop_full.float().mean().item())
        # Narrow EVERY mask TRL composes into its loss mask, else untrained tokens inflate the normalizer.
        present = [name for name in ("completion_mask", "tool_mask") if result.get(name) is not None]
        narrowed = narrow_loss_masks(drop, *(result[name] for name in present))
        result.update(zip(present, narrowed, strict=True))
        # Recompute the global DAPO normalizer post-drop; the gate is rank-uniform, so the gather is safe.
        if "num_items_in_batch" in result:
            loss_mask = effective_loss_mask(result)
            if loss_mask is None:
                raise RuntimeError(
                    "drop_degenerate_groups cannot recompute the global DAPO normalizer: the scored "
                    "batch carries no completion_mask, so the post-drop token count is unknowable and "
                    "the loss would normalize by the pre-drop count."
                )
            result["num_items_in_batch"] = gathered_num_items(loss_mask, self.accelerator.gather)

    def _apply_token_mass_balance(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Log the net token mass and, under ``balance_token_mass``, cancel it; a token weighs its place in the loss
        times TRL's vLLM IS ratio. Train mode only."""
        if not self.model.training or self._fuses_round:
            return
        loss_mask = effective_loss_mask(result)
        if loss_mask is None:
            raise RuntimeError(
                "The net token mass cannot be weighed: TRL's scored batch carries no completion_mask, so no "
                "row's trained token count is known."
            )
        advantages = result["advantages"]
        balance = record_token_mass(
            advantages,
            loss_mask.to(advantages.dtype),
            result.get("importance_sampling_ratio"),
            self.accelerator.gather,
            self._metrics["train"],
            self._balance_token_mass,
        )
        if balance is not None:
            self._install_advantages(result, balance.apply(self.accelerator.gather(advantages)), "balance_token_mass")

    def _clamp_kl_reference(self, result: dict[str, torch.Tensor | Any]) -> None:
        """``old_per_token_logps`` and ``ref_per_token_logps`` exist only when ``beta != 0`` and TRL's recompute gate
        fired, config verdicts every rank shares, so all or none reach the all-reduce."""
        old_logps = result.get("old_per_token_logps")
        ref_logps = result.get("ref_per_token_logps")
        if old_logps is None or ref_logps is None:
            return
        result["ref_per_token_logps"], clamped = clamp_ref_logps(ref_logps, old_logps)
        mode = "train" if self.model.training else "eval"
        clamped_tokens, loss_tokens = world_sums(kl_clamp_counts(clamped, effective_loss_mask(result)))
        self._metrics[mode][KL_CLAMP_FRAC_KEY].append(clamped_tokens / loss_tokens if loss_tokens else 0.0)

    def _gathered_rewards(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``(rewards, unscorable)``, or ``None`` outside train; ``rewards`` aggregates as TRL's
        ``sum_then_normalize``. A missing stash in train mode raises rather than leave the hook unapplied."""
        if not self.model.training:
            return None
        if self._last_rewards_per_func is None:
            raise RuntimeError(
                "An advantage hook (RLRR / drop_degenerate_groups / scale_rewards_std_floor / use_maxrl) is armed "
                "but no gathered rewards were stashed for this generation batch: TRL's scoring no "
                "longer goes through _calculate_rewards, so the hook would silently leave TRL's "
                "advantages in place."
            )
        rewards_per_func = self._last_rewards_per_func
        weights = self.reward_weights.to(rewards_per_func.device).unsqueeze(0)
        rewards = (rewards_per_func * weights).nansum(dim=1)  # [total], gathered order
        return rewards, torch.isnan(rewards_per_func).all(dim=1)

    def _local_slice(self, full: torch.Tensor, n_local: int) -> torch.Tensor:
        """TRL's world-order process slice. Hooks compute on the full gathered set, where groups are contiguous, so a
        group may span two ranks."""
        start = self.accelerator.process_index * n_local
        return full[start : start + n_local]

    def _install_advantages(
        self, result: dict[str, torch.Tensor | Any], advantages_full: torch.Tensor, what: str
    ) -> None:
        """Slice to this rank, install, and realign TRL's advantage log. TRL fills ``_logs["advantages"]`` before any
        hook runs, in world order and length, so overwriting that tail realigns the record row for row."""
        local = self._local_slice(advantages_full, result["advantages"].shape[0])
        result["advantages"] = local.to(device=result["advantages"].device, dtype=result["advantages"].dtype)
        logged = self._logs["advantages"]
        replacement = advantages_full.tolist()
        if len(logged) < len(replacement):
            raise RuntimeError(
                f"{what} cannot realign the completions record: TRL logged {len(logged)} advantages "
                f"for this generation batch but the recomputed set has {len(replacement)}. Overwriting "
                f"the tail would attribute each row's advantage to the wrong completion."
            )
        for i, value in enumerate(replacement):
            logged[len(logged) - len(replacement) + i] = value
