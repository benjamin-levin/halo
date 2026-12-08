"""The delta weight push (``HALO_WEIGHT_SYNC_DELTA_PUSH``): once a full push landed, a merged-LoRA push re-sends only the
blocks holding a tensor whose merged value can change, and the engine keeps every other tensor as the full push left it.

vLLM 0.32's layerwise reload counts each module's tensors and rebuilds a module that received some but not all of
them from uninitialized storage, while a module that received nothing keeps its tensors. So a delta sends whole
blocks (a decoder layer's ``self_attn`` or ``mlp``, every tensor under it), which hold every fused projection the engine
packs together. research/push-delta/DESIGN.md has the evidence."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, cast, get_args

import torch

from halo.env import env_str
from halo.runtime.dtensor import to_local

DeltaPushMode = Literal["off", "on", "audit"]
DELTA_PUSH_ENV = "HALO_WEIGHT_SYNC_DELTA_PUSH"


def resolve_delta_push_mode() -> DeltaPushMode:
    """``off`` (default), ``on``, or ``audit``: ``on`` plus a full push after every delta and a check that the engine's
    log-probs did not move, for a smoke run."""
    raw = (env_str(DELTA_PUSH_ENV) or "off").strip().lower()
    mode = {"0": "off", "false": "off", "1": "on", "true": "on"}.get(raw, raw)
    if mode not in get_args(DeltaPushMode):
        raise ValueError(f"{DELTA_PUSH_ENV}={raw!r} is not one of {get_args(DeltaPushMode)}.")
    return cast(DeltaPushMode, mode)


def push_block(name: str) -> str:
    """The block a tensor rides with: below the first layer index, the module under it (``model.layers.3.self_attn``);
    elsewhere the tensor's own module (``model.embed_tokens``)."""
    parts = name.split(".")
    index = next((i for i, part in enumerate(parts[:-1]) if part.isdigit()), None)
    if index is not None and index + 2 < len(parts):
        return ".".join(parts[: index + 2])
    return ".".join(parts[:-1])


@dataclass(frozen=True)
class DeltaPlan:
    blocks: frozenset[str]
    # Trainer parameter names (``named_parameters``) a delta push sends.
    sent: frozenset[str]


def plan_delta(
    dense: Iterable[tuple[str, torch.nn.Parameter]],
    plain_name: Callable[[str], str | None],
    changing: Callable[[torch.nn.Parameter], bool],
    ep_roots: Iterable[str],
) -> DeltaPlan | None:
    """The blocks holding a dense tensor ``changing`` says can move between pushes, and every dense tensor in them.
    ``None`` where a delta saves nothing or is not covered: no tensor changes, every block does, or a changing tensor
    sits inside an EP layer, whose buffers and experts go by another path."""
    named = [(name, plain_name(name), param) for name, param in dense]
    named = [(name, plain, param) for name, plain, param in named if plain is not None]
    changed = [(name, plain) for name, plain, param in named if changing(param)]
    roots = tuple(f"{root}." for root in ep_roots)
    if not changed or any(name.startswith(roots) for name, _plain in changed):
        return None
    blocks = frozenset(push_block(plain) for _name, plain in changed)
    sent = frozenset(name for name, plain, _param in named if push_block(plain) in blocks)
    if len(sent) == len(named):
        return None
    return DeltaPlan(blocks, sent)


def _checksum(local: torch.Tensor) -> torch.Tensor:
    """The sum of the raw words, mod 2**32 for a whole number of int32 words: one read, no widened copy. Order-free, so
    the same on every run."""
    raw = local.detach().contiguous().reshape(-1).view(torch.uint8)
    if raw.numel() % 4 == 0:
        return raw.view(torch.int32).sum(dtype=torch.int32).to(torch.int64)
    return raw.sum(dtype=torch.int64)


def fingerprint(tensors: Iterable[tuple[str, torch.Tensor]]) -> dict[str, tuple]:
    """Rank-local: per tensor, its local shard's dtype, shape and checksum, one host read per device. A guard against a
    pushed-once tensor moving, not a proof: the plan's tensors are frozen by construction."""
    meta: dict[str, tuple] = {}
    sums: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
    for name, tensor in tensors:
        local = to_local(tensor)
        meta[name] = (str(local.dtype), tuple(local.shape))
        sums.setdefault(local.device, []).append((name, _checksum(local)))
    result: dict[str, tuple] = {}
    for entries in sums.values():
        values = torch.stack([total for _name, total in entries]).cpu().tolist()
        for (name, _total), value in zip(entries, values, strict=True):
            result[name] = (*meta[name], value)
    return result
