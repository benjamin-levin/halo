"""Hooks that train an EAGLE-3 head from the policy's own forward: a grad-enabled training forward holds the residual
stream entering each tapped layer and the token embeddings, detached, and the head's test-time-training chain loss
(each step fed the previous step's own residual, as the engine drafts) is backpropagated into the head alone, against
the policy's distribution where the forward computed its logits. The policy's graph, loss and gradients are
untouched."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.draft.eagle3_head import Eagle3DraftHead
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, input_embedding_backbone

# EAGLE-3's weight on chain step j, 0.8^j, as its training recipe sets it.
CHAIN_STEP_DECAY = 0.8


class DraftStepSums(NamedTuple):
    """This rank's sums since the last optimizer step: the chain's weighted cross-entropy, the first step's drafts naming
    the sampled token, and the positions the first step scored, which normalize both."""

    loss_sum: torch.Tensor
    top1_sum: torch.Tensor
    positions: torch.Tensor


def _shifted(values: torch.Tensor, by: int) -> torch.Tensor:
    """``values`` moved ``by`` positions left along the sequence, zero-padded at the end."""
    return F.pad(values[:, by:], (0, 0) * (values.dim() - 2) + (0, by))


def draft_chain_loss(
    head: Eagle3DraftHead,
    taps: torch.Tensor,
    embeddings: torch.Tensor,
    ids: torch.Tensor,
    valid: torch.Tensor,
    *,
    steps: int,
    target_logits: torch.Tensor | None = None,
    target_in_draft_vocab: bool = False,
) -> tuple[torch.Tensor, DraftStepSums]:
    """The test-time-training chain loss over ``steps`` draft steps, with its graph, and its detached sums. Step ``j``
    at index ``t`` reads token ``t+1+j``'s embedding and step ``j-1``'s residual at ``t`` (the taps' ``fc`` at step 0),
    at position ``t+j``, attending causally over step 0's keys and to its own index in every later step, and predicts
    token ``t+2+j`` with weight ``CHAIN_STEP_DECAY ** j``. ``target_logits`` are the policy's logits over the last rows
    of each sequence, where a row's distribution (restricted to the draft vocabulary) is the target; elsewhere the
    sampled token is, whose expected cross-entropy is the same objective's. ``target_in_draft_vocab``: the logits are
    already restricted to the draft vocabulary (a held capture keeps only that slice)."""
    batch, length = ids.shape
    positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
    causal = torch.ones(length, length, dtype=torch.bool, device=ids.device).tril()
    first_keys = causal & valid[:, None, :]
    own_index = torch.eye(length, dtype=torch.bool, device=ids.device).expand(batch, -1, -1)
    soft = None
    if target_logits is not None:
        in_draft = target_logits if target_in_draft_vocab else target_logits[..., head.draft_target_ids()]
        soft = torch.softmax(in_draft.float(), dim=-1)
        soft_start = length - soft.size(1)
    hidden, cache = head.fc(taps), []
    total = taps.new_zeros((), dtype=torch.float32)
    top1 = scored_count = None
    for step in range(steps):
        queries = length - 2 - step
        if queries <= 0:
            break
        mask = torch.cat([first_keys, *[own_index] * step], dim=-1).unsqueeze(1)
        hidden = head.step(_shifted(embeddings, 1 + step), hidden, positions + step, mask, cache)
        log_probs = torch.log_softmax(head.logits(hidden)[:, :queries].float(), dim=-1)
        sampled = head.draft_targets(ids[:, 2 + step :])
        scored = valid[:, :queries] & valid[:, 1 + step : length - 1] & valid[:, 2 + step :]
        losses = -log_probs.gather(-1, sampled.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        keep = scored & (sampled != LABEL_IGNORE_INDEX)
        if soft is not None:
            # Index t's target is the distribution of position t+1+step.
            first = max(0, soft_start - 1 - step)
            targets = soft[:, first + 1 + step - soft_start : length - 1 - soft_start]
            losses[:, first:] = -(targets * log_probs[:, first:]).sum(-1)
            keep[:, first:] = scored[:, first:]
        total = total + CHAIN_STEP_DECAY**step * (losses * keep).sum()
        if step == 0:
            top1 = ((log_probs.detach().argmax(-1) == sampled) & keep).sum()
            scored_count = keep.sum()
    if top1 is None:
        zero = total.new_zeros(())
        return total, DraftStepSums(zero, zero, zero)
    return total, DraftStepSums(total.detach(), top1, scored_count)


class DraftForwardTerm:
    """Hooks on ``model``'s backbone, its input embedding and its tapped decoder layers. Tap ``i`` is the residual stream
    entering decoder layer ``i``, vLLM's ``eagle_aux_hidden_state_layer_ids`` convention. A forward of a frozen or no-grad pass, or a
    reentrant checkpoint's recompute, leaves the capture unarmed.

    ``deferred``: a finished capture is queued instead of trained at once (its target logits cut to the draft
    vocabulary), and :meth:`run_queued` trains the queue later, so the loss forward pays only for the capture.
    ``chunk_tokens``: the chain loss runs over row chunks of about this many tokens, backward per chunk."""

    def __init__(
        self,
        model: nn.Module,
        head: Eagle3DraftHead,
        tap_layers: tuple[int, ...],
        *,
        chain_steps: int = 1,
        deferred: bool = False,
        chunk_tokens: int = 4096,
    ):
        backbone = backbone_with_layers(model)
        layers = decoder_layers(backbone)
        if len(tap_layers) != 3 or not all(0 < index < len(layers) for index in tap_layers):
            raise ValueError(
                f"An EAGLE-3 head reads three taps inside the trunk's {len(layers)} decoder layers, and its config "
                f"names {list(tap_layers)}. Train the head on this model's layer count."
            )
        self._head = head
        self._tap_layers = tap_layers
        self._chain_steps = chain_steps
        self._sums: DraftStepSums | None = None
        # A finished forward's capture, waiting for the logits the output embedding may compute next.
        self._pending: tuple[torch.Tensor, ...] | None = None
        self._deferred = deferred
        self._chunk_tokens = chunk_tokens
        # Deferred captures: (ids, valid, embeddings, taps, target logits over the draft vocabulary or None).
        self._queue: list[tuple[torch.Tensor | None, ...]] = []
        self._disarm()
        # A multimodal composite (Mistral3, Gemma 4) embeds the ids itself and calls the text tower with inputs_embeds
        # alone: arm on the composite, which sees the ids, before the embedding runs.
        composite = input_embedding_backbone(model)
        if composite is not None and composite is not backbone:
            composite.register_forward_pre_hook(self._arm, with_kwargs=True)
        backbone.register_forward_pre_hook(self._arm, with_kwargs=True)
        model.get_input_embeddings().register_forward_hook(self._capture_embeddings)
        for slot, index in enumerate(tap_layers):
            layers[index].register_forward_pre_hook(partial(self._capture_tap, slot))
        backbone.register_forward_hook(self._hold_capture, with_kwargs=True)
        model.get_output_embeddings().register_forward_hook(self._run_on_logits)

    def _disarm(self) -> None:
        self._armed = False
        self._input_ids = self._attention_mask = self._embeddings = None
        self._taps: list[torch.Tensor | None] = [None] * len(self._tap_layers)

    def _arm(self, module: nn.Module, args, kwargs) -> None:
        if self._armed and kwargs.get("input_ids", args[0] if args else None) is None:
            return  # the composite armed this forward with its ids and has embedded them
        self._flush(None)
        self._disarm()
        if not (module.training and torch.is_grad_enabled()):
            return
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None:
            raise ValueError(
                "rollout_draft_online reads the row's token ids off the backbone's call, and this forward passed "
                "inputs_embeds alone. Train the draft on a text model called with input_ids."
            )
        if kwargs.get("position_ids") is not None and kwargs.get("attention_mask") is None:
            raise ValueError(
                "rollout_draft_online drafts within one sequence per row, and this forward packs rows by position_ids. "
                "Turn packing off (packed_microbatch_tokens unset) for an online draft."
            )
        self._armed = True
        self._input_ids, self._attention_mask = input_ids, kwargs.get("attention_mask")

    def _capture_embeddings(self, module, _args, output) -> None:
        """The table's rows as the engine's drafter reads them: it embeds through the shared ``embed_tokens`` table
        alone, while a scaled embedding (Gemma's ``embed_scale``, sqrt(hidden)) multiplies inside the HF module."""
        if self._armed:
            self._embeddings = (output / getattr(module, "embed_scale", 1.0)).detach()

    def _capture_tap(self, slot: int, _module, args) -> None:
        if self._armed:
            self._taps[slot] = args[0].detach()

    def _hold_capture(self, _module, _args, _kwargs, output):
        if self._armed:
            mask = self._attention_mask
            ids = self._input_ids
            valid = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.bool()
            self._pending = (ids, valid, self._embeddings, torch.cat(self._taps, dim=-1))
        self._disarm()
        return output

    def _run_on_logits(self, _module, _args, output):
        """The policy's logits over a forward's last rows, ``[batch, rows, vocab]``, are its distribution to fit; a
        call of another shape (a chunked head) leaves the sampled tokens as the target."""
        pending = self._pending
        if pending is not None and output.dim() == 3 and output.shape[:1] == pending[0].shape[:1]:
            self._flush(output.detach())
        return output

    def _flush(self, target_logits: torch.Tensor | None) -> None:
        """Run the held capture's chain loss into the head, against ``target_logits`` where given."""
        if self._pending is None:
            return
        ids, valid, embeddings, taps = self._pending
        self._pending = None
        if self._deferred:
            if target_logits is not None:
                target_logits = target_logits[..., self._head.draft_target_ids().to(target_logits.device)]
            self._queue.append((ids, valid, embeddings, taps, target_logits))
            return
        self._train(ids, valid, embeddings, taps, target_logits, in_draft_vocab=False)

    @property
    def queued(self) -> int:
        return len(self._queue)

    def hold_pending(self) -> None:
        """Queue a capture no logits followed (deferred mode), against its sampled tokens."""
        self._flush(None)

    def held_bytes(self) -> int:
        """Bytes the queued captures hold (deferred mode): what the step carries until the next launch."""
        return sum(t.numel() * t.element_size() for capture in self._queue for t in capture if t is not None)

    def take_queued(self) -> list[tuple[torch.Tensor | None, ...]]:
        """The queued captures, released from the term: :meth:`run_queued` trains them, on another thread if need be."""
        queue, self._queue = self._queue, []
        return queue

    def run_queued(self, queue: list[tuple[torch.Tensor | None, ...]] | None = None) -> None:
        """Train the head on ``queue`` (every queued capture when None) and release it, its gradients and sums
        accumulated as an inline flush would. The kernels go to the current stream, and nothing here waits on the
        device."""
        queue = self.take_queued() if queue is None else queue
        while queue:
            ids, valid, embeddings, taps, target = queue.pop(0)
            self._train(ids, valid, embeddings, taps, target, in_draft_vocab=True)

    def _train(self, ids, valid, embeddings, taps, target_logits, *, in_draft_vocab: bool) -> None:
        """The chain loss over row chunks of at most ``chunk_tokens`` tokens, each chunk's backward run before the
        next, so the peak is one chunk's draft-vocabulary logits per chain step instead of the whole batch's."""
        head = self._head
        if head.embed_tokens is not None:
            embeddings = F.embedding(ids, head.embed_tokens.to(taps.device, taps.dtype))
        rows = max(1, self._chunk_tokens // max(1, ids.size(1)))
        for start in range(0, ids.size(0), rows):
            part = slice(start, start + rows)
            with torch.enable_grad(), torch.autocast(taps.device.type, dtype=torch.bfloat16):
                loss, sums = draft_chain_loss(
                    head,
                    taps[part],
                    embeddings[part],
                    ids[part],
                    valid[part],
                    steps=self._chain_steps,
                    target_logits=None if target_logits is None else target_logits[part],
                    target_in_draft_vocab=in_draft_vocab,
                )
            # No host sync: a capture that scored nothing has a zero loss and adds zero gradients; a chain too short
            # for one step has no graph at all.
            if loss.requires_grad:
                loss.backward()
            self._accumulate(sums)

    def _accumulate(self, sums: DraftStepSums) -> None:
        self._sums = (
            sums if self._sums is None else DraftStepSums(*(a + b for a, b in zip(self._sums, sums, strict=False)))
        )

    def take_sums(self, device: torch.device) -> DraftStepSums:
        """The sums since the last call, zeros on a rank that scored nothing, and starts the next window. A capture no
        logits followed is run first, against its sampled tokens."""
        self._flush(None)
        sums, self._sums = self._sums, None
        if sums is None:
            zero = torch.zeros((), device=device)
            return DraftStepSums(zero, zero.clone(), zero.clone())
        return DraftStepSums(*(value.to(device, torch.float32) for value in sums))
