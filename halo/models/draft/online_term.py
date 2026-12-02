"""Hooks that train an EAGLE-3 head from the policy's own forward: a grad-enabled training forward of the backbone
holds the residual stream entering each tapped layer and the token embeddings, detached, and once the
backbone returns the head's cross-entropy on each row's token ``t+2`` is backpropagated into the head alone. The
policy's graph, loss and gradients are untouched."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.draft.eagle3_head import Eagle3DraftHead
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers


class DraftStepSums(NamedTuple):
    """This rank's sums since the last optimizer step: the head's cross-entropy, the drafts naming the sampled token
    and the positions scored."""

    loss_sum: torch.Tensor
    top1_sum: torch.Tensor
    positions: torch.Tensor


class DraftForwardTerm:
    """Hooks on ``model``'s backbone, its input embedding and its tapped decoder layers. Tap ``i`` is the residual stream
    entering decoder layer ``i``, vLLM's ``eagle_aux_hidden_state_layer_ids`` convention. A forward of a frozen or no-grad pass, or a
    reentrant checkpoint's recompute, leaves the capture unarmed."""

    def __init__(self, model: nn.Module, head: Eagle3DraftHead, tap_layers: tuple[int, ...]):
        backbone = backbone_with_layers(model)
        layers = decoder_layers(backbone)
        if len(tap_layers) != 3 or not all(0 < index < len(layers) for index in tap_layers):
            raise ValueError(
                f"An EAGLE-3 head reads three taps inside the trunk's {len(layers)} decoder layers, and its config "
                f"names {list(tap_layers)}. Train the head on this model's layer count."
            )
        self._head = head
        self._tap_layers = tap_layers
        self._sums: DraftStepSums | None = None
        self._disarm()
        backbone.register_forward_pre_hook(self._arm, with_kwargs=True)
        model.get_input_embeddings().register_forward_hook(self._capture_embeddings)
        for slot, index in enumerate(tap_layers):
            layers[index].register_forward_pre_hook(partial(self._capture_tap, slot))
        backbone.register_forward_hook(self._run_head, with_kwargs=True)

    def _disarm(self) -> None:
        self._armed = False
        self._input_ids = self._attention_mask = self._embeddings = None
        self._taps: list[torch.Tensor | None] = [None] * len(self._tap_layers)

    def _arm(self, module: nn.Module, args, kwargs) -> None:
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

    def _run_head(self, _module, _args, _kwargs, output):
        if not self._armed:
            return output
        ids, mask, embeddings, taps = self._input_ids, self._attention_mask, self._embeddings, self._taps
        self._disarm()
        valid = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.bool()
        self._accumulate(self._loss(ids, valid, embeddings, torch.cat(taps, dim=-1)))
        return output

    def _loss(
        self, ids: torch.Tensor, valid: torch.Tensor, embeddings: torch.Tensor, taps: torch.Tensor
    ) -> DraftStepSums:
        """Index ``t`` reads token ``t+1``'s embedding and predicts token ``t+2``; the row's last two index nothing."""
        head = self._head
        if head.embed_tokens is not None:
            embeddings = F.embedding(ids, head.embed_tokens.to(taps.device, taps.dtype))
        next_embeds = torch.cat([embeddings[:, 1:], embeddings[:, -1:]], dim=1)
        positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
        with torch.enable_grad(), torch.autocast(taps.device.type, dtype=torch.bfloat16):
            logits = head(taps, next_embeds, positions, valid)
        scored = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
        targets = head.draft_targets(ids[:, 2:]).masked_fill(~scored, LABEL_IGNORE_INDEX)
        flat_logits = logits[:, :-2].reshape(-1, logits.size(-1)).float()
        flat_targets = targets.reshape(-1)
        loss_sum = F.cross_entropy(flat_logits, flat_targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
        loss_sum.backward()
        kept = flat_targets != LABEL_IGNORE_INDEX
        top1 = (flat_logits.detach().argmax(-1) == flat_targets) & kept
        return DraftStepSums(loss_sum.detach(), top1.sum(), kept.sum())

    def _accumulate(self, sums: DraftStepSums) -> None:
        self._sums = (
            sums if self._sums is None else DraftStepSums(*(a + b for a, b in zip(self._sums, sums, strict=False)))
        )

    def take_sums(self, device: torch.device) -> DraftStepSums:
        """The sums since the last call, zeros on a rank that scored nothing, and starts the next window."""
        sums, self._sums = self._sums, None
        if sums is None:
            zero = torch.zeros((), device=device)
            return DraftStepSums(zero, zero.clone(), zero.clone())
        return DraftStepSums(*(value.to(device, torch.float32) for value in sums))
