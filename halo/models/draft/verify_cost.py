"""The rollout server's verify-cost curve and the draft shape it picks per batch size. One verify step of N tokens
streams the shared weights once plus every expert the N tokens route to, ``1 - (1 - k/E)^N`` of each layer's bank, or
is compute-bound past the ridge, so on a MoE model each drafted token is paid for in expert loads at small batch, and
the deepest chain or widest tree is not the fastest one."""

from __future__ import annotations

import heapq
from typing import NamedTuple

from halo.models.introspection.config_access import text_config

# A second..fifth candidate's chance of being right where every higher-ranked one was wrong, for a tree's siblings.
RANK_COVERAGE = (0.45, 0.25, 0.15, 0.1)
# The bound on a searched tree's node budget per sequence.
TREE_NODE_BUDGETS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
# The share of the best speedup a batch-size range's depth may give up before the schedule opens a new range.
SCHEDULE_TOLERANCE = 0.02


class ServingProfile(NamedTuple):
    """What a serving stack adds to the roofline: a fixed cost per target step, a cost per verified row, a fixed cost per
    draft step (its launches and sampling), the share of HBM bandwidth a step reaches, and the share of a sequence's
    extra verify rows that route to experts its first row already loaded."""

    step_ms: float
    verify_token_us: float
    draft_step_ms: float
    memory_eta: float = 1.0
    routing_locality: float = 0.0


# H100 + gpt-oss-20b, vLLM 0.32.0, public EAGLE-3 head. OFFLINE_ENGINE: vLLM's offline LLM API at 8 rollouts, 912 tok/s
# plain and 1137 at k=3 (935 and 1193 modelled). ROLLOUT_SERVER: Halo's vLLM server at 8 active sequences (GPU 98.6%
# busy), unprofiled: a plain step of 7.6 ms (server ITL) and a k=3 step of 10.8 ms, the profiled k=3 step (11.5 ms:
# verify 10.2, draft and sampling 0.47 per draft step) scaled by the profiler's plain ratio 7.6/8.1. The verify step's
# extra time is expert loading (fused MoE 5.4 to 7.5 ms profiled); efficiency and locality are solved from the two step
# times with a small fixed cost.
OFFLINE_ENGINE = ServingProfile(step_ms=0.3, verify_token_us=5.0, draft_step_ms=0.2)
ROLLOUT_SERVER = ServingProfile(
    step_ms=0.1, verify_token_us=0.0, draft_step_ms=0.32, memory_eta=1.095, routing_locality=0.75
)


class GpuRoofline(NamedTuple):
    """HBM bandwidth in TB/s, dense bf16 TFLOP/s, and the share of that peak a verify GEMM reaches."""

    mem_tbs: float
    bf16_tflops: float
    verify_eta: float = 0.5


# Keyed by the manifest's hardware names; B300's figures are vendor estimates.
GPU_ROOFLINES: dict[str, GpuRoofline] = {
    "H100": GpuRoofline(3.35, 989.0),
    "H200": GpuRoofline(4.8, 989.0),
    "B200": GpuRoofline(8.0, 2250.0),
    "B300": GpuRoofline(8.0, 2500.0),
    "RTX 6000 PRO": GpuRoofline(1.792, 500.0),
}


class DraftAcceptance(NamedTuple):
    """The chance the first drafted token is accepted, and each later one given its parent was."""

    first: float
    later: float


class ModelCost(NamedTuple):
    """Bytes one verify step streams: the weights every token reads, and each layer's whole expert bank, of ``experts``
    experts of which a token routes to ``top_k``. ``active_params`` sets the compute, ``draft_bytes`` one draft step."""

    shared_bytes: float
    expert_bytes: float
    experts: int
    top_k: int
    active_params: float
    draft_bytes: float


class DraftShape(NamedTuple):
    """A draft of ``depth`` steps and at most ``width`` branches per step, ``nodes`` drafted tokens per sequence, and
    what it yields: tokens per sequence per round and tokens/s over plain decoding."""

    depth: int
    width: int
    nodes: int
    tokens_per_round: float
    speedup: float


def _attention_params(text) -> int:
    hidden = text.hidden_size
    head_dim = getattr(text, "head_dim", None) or hidden // text.num_attention_heads
    gate = 2 if getattr(text, "attn_output_gate", False) else 1
    query = text.num_attention_heads * head_dim
    return hidden * query * gate + 2 * hidden * text.num_key_value_heads * head_dim + query * hidden


def build_model_cost(config, *, bytes_per_weight: float = 2.0, draft_vocab: int = 32000) -> ModelCost:
    """Byte counts of ``config``'s text tower and of a one-layer EAGLE-3 head on it (three taps, ``draft_vocab``
    outputs). Linear-attention layers are counted as full attention, which only moves the shared bytes."""
    text = text_config(config)
    hidden, layers = text.hidden_size, text.num_hidden_layers
    experts = getattr(text, "num_local_experts", None) or getattr(text, "num_experts", None) or 0
    top_k = getattr(text, "num_experts_per_tok", None) or getattr(text, "top_k_experts", None) or 0
    if experts:
        expert_ffn = getattr(text, "moe_intermediate_size", None) or text.intermediate_size
        shared_ffn = getattr(text, "shared_expert_intermediate_size", None) or 0
        per_expert, per_layer_shared = 3 * hidden * expert_ffn, 3 * hidden * shared_ffn
    else:
        per_expert, per_layer_shared = 0, 3 * hidden * text.intermediate_size
    shared = layers * (_attention_params(text) + per_layer_shared) + text.vocab_size * hidden
    expert_total = layers * experts * per_expert
    draft = 3 * hidden * hidden + 12 * hidden * hidden + draft_vocab * hidden
    return ModelCost(
        shared_bytes=bytes_per_weight * shared,
        expert_bytes=bytes_per_weight * expert_total,
        experts=experts,
        top_k=top_k,
        active_params=shared + layers * top_k * per_expert,
        draft_bytes=bytes_per_weight * draft,
    )


def verify_ms(
    gpu: GpuRoofline, cost: ModelCost, batch: int, tokens: float, profile: ServingProfile = ROLLOUT_SERVER
) -> float:
    """One target step over ``tokens`` rows of ``batch`` sequences: the bytes it streams or its compute, whichever
    binds. A sequence's rows past its first route partly to experts already loaded (``routing_locality``)."""
    routed = batch + (tokens - batch) * (1.0 - profile.routing_locality)
    loaded = 1.0 - (1.0 - cost.top_k / cost.experts) ** routed if cost.experts else 0.0
    streamed = cost.shared_bytes + cost.expert_bytes * loaded
    memory_ms = streamed / (gpu.mem_tbs * 1e12 * profile.memory_eta) * 1e3
    compute_ms = 2 * cost.active_params * tokens / (gpu.bf16_tflops * 1e12 * gpu.verify_eta) * 1e3
    return max(memory_ms, compute_ms) + profile.step_ms + tokens * profile.verify_token_us / 1e3


def draft_ms(gpu: GpuRoofline, cost: ModelCost, depth: int, profile: ServingProfile = ROLLOUT_SERVER) -> float:
    return depth * (cost.draft_bytes / (gpu.mem_tbs * 1e12 * profile.memory_eta) * 1e3 + profile.draft_step_ms)


def _child_probs(depth: int, acceptance: DraftAcceptance, width: int) -> list[float]:
    accepted = acceptance.first if depth == 0 else acceptance.later
    probs, missed = [accepted], 1.0 - accepted
    for coverage in RANK_COVERAGE[: width - 1]:
        probs.append(missed * coverage)
        missed *= 1.0 - coverage
    return probs


def tree_tokens(nodes: int, depth: int, width: int, acceptance: DraftAcceptance) -> tuple[float, int]:
    """Expected tokens per sequence per round of the best tree within the bounds (the top nodes by path probability,
    EAGLE-2's rule), and the depth it reaches. ``width`` 1 is a chain."""
    per_depth = [0] * depth
    heap = [(-p, 0, p) for p in _child_probs(0, acceptance, width)]
    heapq.heapify(heap)
    total, used, deepest = 1.0, 0, 0
    while heap and used < nodes:
        _, level, p = heapq.heappop(heap)
        if level >= depth or per_depth[level] >= width:
            continue
        per_depth[level] += 1
        total += p
        used += 1
        deepest = max(deepest, level + 1)
        for q in _child_probs(level + 1, acceptance, width):
            heapq.heappush(heap, (-(p * q), level + 1, p * q))
    return total, deepest


def plain_tokens_per_s(
    gpu: GpuRoofline, cost: ModelCost, batch: int, profile: ServingProfile = ROLLOUT_SERVER
) -> float:
    return batch / verify_ms(gpu, cost, batch, batch, profile) * 1e3


def resolve_draft_shape(
    gpu: GpuRoofline,
    cost: ModelCost,
    batch: int,
    acceptance: DraftAcceptance,
    *,
    max_depth: int,
    max_width: int = 1,
    profile: ServingProfile = ROLLOUT_SERVER,
) -> DraftShape:
    """The depth, width and node budget per sequence with the most tokens/s at ``batch`` concurrent sequences; depth 0
    (no draft) where every draft is slower than plain decoding."""
    plain = plain_tokens_per_s(gpu, cost, batch, profile)
    best = DraftShape(0, 1, 0, 1.0, 1.0)
    for width in range(1, max_width + 1):
        for depth in range(1, max_depth + 1):
            budgets = {depth, *(n for n in TREE_NODE_BUDGETS if depth <= n <= depth * width)}
            for nodes in sorted(budgets):
                tokens, reached = tree_tokens(nodes, depth, width, acceptance)
                round_ms = verify_ms(gpu, cost, batch, batch * (nodes + 1), profile) + draft_ms(
                    gpu, cost, reached, profile
                )
                speedup = batch * tokens / round_ms * 1e3 / plain
                if speedup > best.speedup:
                    best = DraftShape(reached, width, nodes, tokens, speedup)
    return best


def round_speedup(
    gpu: GpuRoofline,
    cost: ModelCost,
    batch: int,
    acceptance: DraftAcceptance,
    depth: int,
    profile: ServingProfile = ROLLOUT_SERVER,
) -> float:
    """Tokens/s of a ``depth`` chain over plain decoding at ``batch``, 1 for no draft."""
    if depth == 0:
        return 1.0
    tokens, _ = tree_tokens(depth, depth, 1, acceptance)
    round_ms = verify_ms(gpu, cost, batch, batch * (depth + 1), profile) + draft_ms(gpu, cost, depth, profile)
    return batch * tokens / round_ms * 1e3 / plain_tokens_per_s(gpu, cost, batch, profile)


def resolve_per_batch_tokens(
    gpu: GpuRoofline, cost: ModelCost, acceptance: DraftAcceptance, *, max_batch: int, max_depth: int
) -> tuple[tuple[int, int, int], ...]:
    """vLLM's ``num_speculative_tokens_per_batch_size``: the best chain depth at every batch size from 1 to
    ``max_batch`` as inclusive ranges, a depth of 0 turning drafting off. A range keeps its depth while that depth stays
    within ``SCHEDULE_TOLERANCE`` of the best, so estimate noise does not split it."""
    schedule: list[list[int]] = []
    for batch in range(1, max_batch + 1):
        best = resolve_draft_shape(gpu, cost, batch, acceptance, max_depth=max_depth)
        if schedule and round_speedup(gpu, cost, batch, acceptance, schedule[-1][2]) >= best.speedup * (
            1 - SCHEDULE_TOLERANCE
        ):
            schedule[-1][1] = batch
        else:
            schedule.append([batch, batch, best.depth])
    return tuple((first, last, depth) for first, last, depth in schedule)


def drained_round_speedup(
    gpu: GpuRoofline,
    cost: ModelCost,
    acceptance: DraftAcceptance,
    schedule: tuple[tuple[int, int, int], ...],
    lengths: list[int],
    profile: ServingProfile = ROLLOUT_SERVER,
) -> float:
    """One on-policy round's speedup: every sequence starts together and the round lasts until the longest ends, so the
    active batch drains and each step drafts the depth ``schedule`` gives the batch still running (as vLLM's
    per-batch-size schedule does). Expected tokens per step stand in for sampled acceptance."""

    def round_ms(depth_of) -> float:
        remaining, elapsed = sorted(float(n) for n in lengths), 0.0
        while remaining:
            batch = len(remaining)
            depth = depth_of(batch)
            tokens = tree_tokens(depth, depth, 1, acceptance)[0] if depth else 1.0
            elapsed += verify_ms(gpu, cost, batch, batch * (depth + 1), profile) + draft_ms(gpu, cost, depth, profile)
            remaining = [n - tokens for n in remaining if n > tokens]
        return elapsed

    def scheduled(batch: int) -> int:
        return next(depth for first, last, depth in schedule if first <= batch <= last)

    return round_ms(lambda _batch: 0) / round_ms(scheduled)


def require_gpu_roofline(name: str) -> GpuRoofline:
    if name not in GPU_ROOFLINES:
        raise ValueError(
            f"rollout_draft_gpu={name!r} has no roofline; choose one of {sorted(GPU_ROOFLINES)}, the GPU the rollout "
            f"server runs on."
        )
    return GPU_ROOFLINES[name]
