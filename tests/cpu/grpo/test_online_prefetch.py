"""rollout_draft_prefetch on the online trainer, against a fake server: each step trains its own batch. The cold first
step rolls its batch out once; every later step joins the round launched for its batch during the previous step, scored
under the weights that sampled it. That round is in flight while the launching step trains, no round follows the last
step, and a push lands only at a round boundary, never mid-round. On two FSDP2 gloo ranks each rank trains its own
batch's slice of the one round, and swaps its own shard. Under rollout_draft_async_ratio
below 1 the steps off its schedule roll their own batch out by the weights they train, unswapped, on the same schedule
on every rank."""

import collections
import contextlib
import fractions
import math
import threading
import types

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from trl import GRPOTrainer

from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer, LookaheadLoader, prefetches_after
from tests.common.gloo import run_gloo_ranks
from tests.common.length_deal import single_process_accelerator, tiny_llama
from tests.common.online_rounds import online_host
from tests.common.rank_rounds import ROWS_PER_RANK, VOCAB, skewed_round

GENERATIONS = 2


def _first(model) -> float:
    """The first weight the model holds: a forward under ``reshard_after_forward=False`` leaves it gathered."""
    param = next(model.parameters()).detach()
    return (param.full_tensor() if isinstance(param, DTensor) else param).flatten()[0].item()


def _version(model, origin: float) -> int:
    return round(_first(model) - origin)


class _Server:
    """Records the version each round is sampled by; a round past the first waits for the step it should overlap."""

    def __init__(self, model, origin, step=lambda: 0):
        self.model, self.origin, self.step = model, origin, step
        self.launched_at = []
        self.version, self.in_flight, self.requests = None, 0, 0
        self.pushes, self.pushed_mid_round, self.overlapped = [], [], []
        self.trained = collections.defaultdict(threading.Event)

    def sync_weights(self):
        self.pushed_mid_round.append(self.in_flight > 0)
        self.version = _version(self.model, self.origin)
        self.pushes.append(self.version)

    def generate(self, prompts, n, **_sampling):
        index, version = self.requests, self.version
        self.launched_at.append(self.step())
        self.requests += 1
        self.in_flight += 1
        # An early round (round r launched at step r-1) must run while that step trains.
        if index and self.launched_at[-1] < index:
            self.overlapped.append(self.trained[index - 1].wait(timeout=10))
        self.in_flight -= 1
        rows = [[version, *prompt] for prompt in prompts for _ in range(n)]
        return {"prompt_ids": prompts, "completion_ids": rows, "logprobs": [[[0.0]] * len(row) for row in rows]}


def _host(monkeypatch, model=None, rank=0, world=1):
    accelerator = single_process_accelerator()
    accelerator.num_processes, accelerator.process_index, accelerator.is_main_process = world, rank, rank == 0
    model = tiny_llama(VOCAB, 0) if model is None else model
    host = online_host(model, slots=ROWS_PER_RANK, budget=64, accelerator=accelerator, packed=False)
    host.model.train()
    host._metrics = {"train": collections.defaultdict(list)}
    host._rlrr_config, host._drop_degenerate_groups = None, False
    host._scale_rewards_std_floor, host._balance_token_mass, host._balances_rank_tokens = 0.0, False, False
    host._last_rewards_per_func, host.beta, host._online_draft = None, 0.0, None
    host._phase_timers = types.SimpleNamespace(span=lambda *_: contextlib.nullcontext())
    host.state, host._last_loaded_step, host._prefetch = types.SimpleNamespace(global_step=0), -1, True
    host._tokenize_prompts = lambda prompts: ([list(prompt) for prompt in prompts], None, {})
    origin = _first(host.model)
    server = _Server(host.model, origin, lambda: host.state.global_step)
    host._prefetch_job, host._prefetch_prompt_ids = None, None
    host.vllm_generation = types.SimpleNamespace(
        sync_weights=server.sync_weights,
        vllm_client=server,
        **dict.fromkeys(("repetition_penalty", "temperature", "top_p", "top_k", "min_p", "logprobs"), None),
        max_completion_length=8,
        structured_outputs_regex=None,
        generation_kwargs={},
    )
    batch, scored = skewed_round(0, 2), []
    batch["old_per_token_logps"] = None

    def trl_build(self, inputs):
        completions, logprobs = self._generate_single_turn(
            [list(row["prompt"]) for row in inputs], None, {}, GENERATIONS
        )
        assert len(logprobs) == len(completions)
        with torch.no_grad():
            self.model(torch.tensor([[1, 2, 3]]))  # the old-policy pass
        scored.append(
            {
                "batch": inputs[0]["batch"],
                "prompts": {tuple(row[1:]) for row in completions},
                "sampled_by": {row[0] for row in completions},
                "scored_under": _version(self.model, origin),
            }
        )
        return dict(batch)

    monkeypatch.setattr(GRPOTrainer, "_generate_and_score_completions", trl_build)
    return host, server, origin, scored


def _expected(ratio: float, steps: int) -> dict[str, list]:
    """What a run of ``steps`` steps at ``ratio`` should do: step s's round is early (launched at step s-1, sampled by
    version s-1) iff the schedule says so after round s-1; otherwise launched at step s, after its push, by version s."""
    early = [s > 0 and prefetches_after(s - 1, ratio) for s in range(steps)]
    sampled = [s - 1 if early[s] else s for s in range(steps)]
    return {
        "early": early,
        "sampled": sampled,
        "launched_at": sampled,
        # One push per step that launches a round: its cold round, or the early round after an early-received one.
        "pushes": sorted({s for s in range(steps) if not early[s]} | {s - 1 for s in range(1, steps) if early[s]}),
    }


@pytest.mark.parametrize(
    ("ratio", "steps"),
    [(r, n) for r in (0.0, 0.25, 0.5, 2 / 3, 1.0, 0.3, 1 / 7) for n in (1, 2, 3, 12, 100)],
)
def test_the_schedule_spreads_floor_n_r_early_rounds_evenly_over_any_n_boundaries(ratio, steps):
    early = [prefetches_after(b, ratio) for b in range(steps)]
    r = fractions.Fraction(ratio).limit_denominator(1 << 20)
    assert sum(early) == math.floor(steps * r)
    # Evenly spread: every window of w boundaries holds floor(w r) or ceil(w r) early ones.
    for width in range(1, steps + 1):
        counts = {sum(early[i : i + width]) for i in range(steps - width + 1)}
        assert counts <= {math.floor(width * r), math.ceil(width * r)}


def test_the_named_ratios_give_their_patterns():
    pattern = lambda ratio: [int(prefetches_after(b, ratio)) for b in range(12)]  # noqa: E731
    assert pattern(1.0) == [1] * 12
    assert pattern(0.0) == [0] * 12
    assert pattern(0.5) == [0, 1] * 6
    assert pattern(0.25) == [0, 0, 0, 1] * 3
    assert pattern(2 / 3) == [0, 1, 1] * 4


@pytest.mark.parametrize("ratio", [1.0, 0.5, 0.0, 2 / 3])
@pytest.mark.parametrize("offload", [False, True], ids=["on-device", "offloaded"])
def test_each_step_scores_last_steps_round_under_its_sampling_weights_while_the_next_one_rolls_out(
    monkeypatch, offload, ratio
):
    host, server, origin, scored = _host(monkeypatch)
    host._prefetch_offload, host._prefetch_async_ratio = offload, ratio
    steps = 6
    batches = [[{"prompt": (step, row), "batch": step} for row in range(GENERATIONS)] for step in range(steps)]
    host._lookahead_loader = LookaheadLoader(batches, 1)
    batch_iter = iter(host._lookahead_loader)
    for step in range(steps):
        inputs = next(batch_iter)
        DistributedOnlineGRPOTrainer._generate_and_score_completions(host, inputs)
        # The scoring weights are swapped back: the step trains the current policy.
        assert _version(host.model, origin) == step and not host._behavior_live
        with torch.no_grad():
            for param in host.model.parameters():
                param.add_(1.0)  # the optimizer step
        host.state.global_step += 1
        server.trained[step].set()  # the round launched at this step waits for its training

    expected = _expected(ratio, steps)
    # Each step trains its own batch.
    assert [s["batch"] for s in scored] == list(range(steps))
    # A round is sampled whole by one version and scored under it: step 0's cold round by version 0, each early round,
    # launched a step before its own, by the previous step's weights, and each on-policy round by the step's own.
    assert [s["sampled_by"] for s in scored] == [{v} for v in expected["sampled"]]
    assert [s["scored_under"] for s in scored] == expected["sampled"]
    assert server.launched_at == expected["launched_at"]
    # Pushes only at round boundaries, once for each step that launches a round; none after the last.
    assert server.pushes == expected["pushes"] and not any(server.pushed_mid_round)
    # Each batch is rolled out once (no orphan round after the last step); every early round ran while the step that
    # launched it trained, a cold round having nothing to overlap.
    assert server.requests == steps
    assert server.overlapped == [True] * sum(expected["early"])
    assert host._prefetch_job is None
    assert len(host._metrics["train"]["prefetch/wait_s"]) == steps
    assert host._metrics["train"]["prefetch/async"] == [float(e) for e in expected["early"]]
    # No copy of the weights is held while no round is requested early.
    assert (host._behavior_weights is None) == (ratio == 0.0)


def test_the_full_ratio_keeps_the_one_step_stale_schedule_and_half_alternates():
    """The literal expectations, beside the derived ones above."""
    assert _expected(1.0, 4) == {
        "early": [False, True, True, True],
        "sampled": [0, 0, 1, 2],
        "launched_at": [0, 0, 1, 2],
        "pushes": [0, 1, 2],
    }
    assert _expected(0.5, 6) == {
        "early": [False, False, True, False, True, False],
        "sampled": [0, 1, 1, 3, 3, 5],
        "launched_at": [0, 1, 1, 3, 3, 5],
        "pushes": [0, 1, 3, 5],
    }


@pytest.mark.parametrize("ratio", [1.0, 0.5])
def test_the_online_heads_push_gate_counts_policy_pushes_below_the_full_ratio(ratio):
    """At 0.5 the policy is pushed at steps 0, 1, 3, 5, ...: a rollout_draft_push_every gate on the step would never
    open again at an even push_every, so below 1 it reads the push count; at 1 it reads the step, as before."""
    host = object.__new__(DistributedOnlineGRPOTrainer)
    host._prefetch, host._prefetch_async_ratio = True, ratio
    steps = [0, 1, 3, 5, 7] if ratio < 1 else [0, 1, 2, 3, 4]
    counts = []
    for step in steps:
        host.state = types.SimpleNamespace(global_step=step)
        counts.append(host._draft_push_count())
    assert counts == [0, 1, 2, 3, 4]


def test_a_failed_request_raises_on_the_trainer_and_leaves_the_trained_weights(monkeypatch):
    host, server, origin, _ = _host(monkeypatch)

    def failing(**_):
        raise ConnectionError("server down")

    server.generate = failing
    with pytest.raises(RuntimeError, match="prefetched rollout request failed"):
        DistributedOnlineGRPOTrainer._generate_and_score_completions(host, [{"prompt": (0, 0), "batch": 0}])
    assert _version(host.model, origin) == 0


def test_eval_and_default_runs_keep_the_synchronous_round(monkeypatch):
    host, server, _, scored = _host(monkeypatch)
    synchronous = []
    monkeypatch.setattr(GRPOTrainer, "_generate_single_turn", lambda self, *a, **k: synchronous.append(1) or ([], []))
    host._prefetch = False
    DistributedOnlineGRPOTrainer._generate_single_turn(host, [[1]], None, {}, GENERATIONS)
    host._prefetch = True
    host.model.eval()
    DistributedOnlineGRPOTrainer._generate_single_turn(host, [[1]], None, {}, GENERATIONS)
    assert synchronous == [1, 1] and server.requests == 0 and host._behavior_weights is None


@pytest.mark.parametrize("refused", ["fused", "is_tp_mode", "is_expert_tp_mode", "is_cp_mode", None])
def test_the_trainer_refuses_prefetch_beside_the_fused_ratio_or_a_shared_slice(refused):
    host = object.__new__(DistributedOnlineGRPOTrainer)
    host._prefetch = True
    host._skips_logprob_pass = refused == "fused"
    layout = dict.fromkeys(("is_tp_mode", "is_expert_tp_mode", "is_cp_mode"), False)
    host.parallelism_config = types.SimpleNamespace(**layout | ({refused: True} if refused in layout else {}))
    with pytest.raises(ValueError, match="rollout_draft_prefetch") if refused else contextlib.nullcontext():
        DistributedOnlineGRPOTrainer._refuse_unservable_prefetch(host)


WORLD = 2


def _sharded_rank(rank: int, ratio: float = 1.0) -> None:
    """One of two FSDP2 ranks (``reshard_after_forward=False``, as the toolkit's default leaves the scoring forward's
    weights gathered). Every collective runs on both ranks before the first assertion."""
    model = tiny_llama(VOCAB, 0)
    mesh = init_device_mesh("cpu", (WORLD,))
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh, reshard_after_forward=False)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)
    shards = list(model.parameters())  # what the optimizer steps
    with pytest.MonkeyPatch.context() as monkeypatch:
        host, server, origin, scored = _host(monkeypatch, model, rank, WORLD)
        host._prefetch_async_ratio = ratio
        steps, trained = 6, []
        # Each rank's own batches, one group of a repeated prompt a step, as TRL's sampler deals them.
        batches = [[{"prompt": (step, rank), "batch": step}] * GENERATIONS for step in range(steps)]
        host._lookahead_loader = LookaheadLoader(batches, 1)
        batch_iter = iter(host._lookahead_loader)
        for step in range(steps):
            DistributedOnlineGRPOTrainer._generate_and_score_completions(host, next(batch_iter))
            trained.append((_version(host.model, origin), round(shards[0].full_tensor().flatten()[0].item() - origin)))
            reshard_fsdp2_modules(model)  # as the loss backward does: the gathered scoring weights are dropped
            with torch.no_grad():
                for shard in shards:
                    shard.add_(1.0)
            host.state.global_step += 1
            server.trained[step].set()
        pushes = list(server.pushes)

        server.generate = lambda **_: (_ for _ in ()).throw(ConnectionError("server down"))
        host._lookahead_loader = LookaheadLoader([batches[0]], 1)
        with pytest.raises(RuntimeError, match="prefetched rollout request failed"):
            DistributedOnlineGRPOTrainer._generate_and_score_completions(host, next(iter(host._lookahead_loader)))
        failed_at = _version(host.model, origin)
        with pytest.raises(RuntimeError, match="ended at different steps"):
            host._launch_round(None if rank else [[0]], GENERATIONS)

    # Each rank trains its own batch at its own step, from its own slice of the one round.
    assert [s["batch"] for s in scored] == list(range(steps))
    assert [s["prompts"] for s in scored] == [{(step, rank)} for step in range(steps)]
    # Sampled whole by one version and scored under it, the scoring forward included, on both ranks.
    expected = _expected(ratio, steps)
    assert [s["sampled_by"] for s in scored] == [{v} for v in expected["sampled"]]
    assert [s["scored_under"] for s in scored] == expected["sampled"]
    assert host._metrics["train"]["prefetch/async"][:steps] == [float(e) for e in expected["early"]]
    # The swap back lands in the shards the optimizer steps, not in the gathered copy the next unshard drops.
    assert trained == [(step, step) for step in range(steps)] and failed_at == steps
    # Each rank keeps a copy of its own shard alone.
    assert not any(isinstance(behavior, DTensor) for behavior in host._behavior_weights)
    assert sum(b.numel() for b in host._behavior_weights) == sum(s.to_local().numel() for s in shards)
    if rank == 0:  # one request a round, for both ranks' batches
        assert server.requests == steps and server.overlapped == [True] * sum(expected["early"])
        assert pushes == expected["pushes"]


@pytest.mark.parametrize("ratio", [1.0, 0.5])
def test_two_fsdp2_ranks_each_train_their_own_slice_scored_under_their_own_swapped_shard(ratio):
    run_gloo_ranks(_sharded_rank, WORLD, ratio)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
