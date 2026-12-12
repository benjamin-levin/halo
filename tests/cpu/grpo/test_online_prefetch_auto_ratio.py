"""rollout_draft_async_ratio: auto. The controller keeps the share of early (one-step-stale) rounds as high as the
measured staleness allows: an accumulator spaces the early rounds evenly for any ratio, the ratio falls while early
rounds' drift is over the budget (a multiple of the trainer-engine gap) and rises under it, stays in [r_min, 1], and
every rank takes the same decision from every rank's measurements."""

import collections
import fractions
import math
import types

import pytest
import torch
import torch.distributed as dist
from trl import GRPOTrainer

from halo.trainers.grpo.early_stop import SAMPLING_LOGP_GAP_KEY
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer, LookaheadLoader, prefetches_after
from halo.trainers.grpo.rollout.async_ratio import RELAX, AsyncRatioController, AsyncRatioSettings
from tests.common.gloo import run_gloo_ranks
from tests.cpu.grpo.test_online_prefetch import GENERATIONS, _host, _version


def _pattern(ratio: float, boundaries: int) -> list[int]:
    control = AsyncRatioController(AsyncRatioSettings(init=ratio))
    return [int(control.advance()) for _ in range(boundaries)]


@pytest.mark.parametrize("ratio", [0.1, 0.25, 0.4, 0.5, 2 / 3, 0.3, 1 / 7, 1.0])
def test_a_constant_ratio_gives_the_fixed_schedule(ratio):
    """The accumulator at a constant ratio is the fixed ratio's evenly spread schedule, round for round."""
    assert _pattern(ratio, 200) == [int(prefetches_after(b, ratio)) for b in range(200)]


def test_the_named_ratios_give_their_patterns():
    assert _pattern(0.4, 10) == [0, 0, 1, 0, 1] * 2
    assert _pattern(0.5, 6) == [0, 1] * 3
    assert _pattern(0.25, 8) == [0, 0, 0, 1] * 2
    assert _pattern(1.0, 4) == [1] * 4


def test_a_moving_ratio_keeps_the_early_rounds_evenly_spaced():
    """Any window's early count is within one of the ratio summed over it, as the ratio moves."""
    control = AsyncRatioController(AsyncRatioSettings(init=0.1, minimum=0.1))
    ratios, early = [], []
    for b in range(300):
        control.ratio = 0.1 + 0.8 * (0.5 + 0.5 * math.sin(b / 20))
        ratios.append(fractions.Fraction(control.ratio).limit_denominator(1 << 20))
        early.append(control.advance())
    for width in (1, 3, 10, 50):
        for i in range(300 - width + 1):
            assert abs(sum(early[i : i + width]) - sum(ratios[i : i + width])) < 1 + 1e-9


def _settings(**overrides):
    return AsyncRatioSettings(**{"budget": 2.0, "init": 0.5, "minimum": 0.1, "eta": 0.25} | overrides)


def test_drift_over_the_budget_lowers_the_ratio_and_under_it_raises_it():
    gap = 0.005  # budget 0.01 nats
    over, under = AsyncRatioController(_settings()), AsyncRatioController(_settings())
    over.update(drift=0.015, gap=gap)
    under.update(drift=0.005, gap=gap)
    assert over.ratio == pytest.approx(0.5 + 0.25 * -0.5)
    assert under.ratio == pytest.approx(0.5 + 0.25 * 0.5)
    assert over.budget_nats == under.budget_nats == pytest.approx(0.01)
    at_budget = AsyncRatioController(_settings())
    at_budget.update(drift=0.01, gap=gap)
    assert at_budget.ratio == pytest.approx(0.5)


def test_without_a_drift_measurement_the_ratio_relaxes_upward_slowly():
    control = AsyncRatioController(_settings())
    control.update(drift=None, gap=0.005)
    assert control.ratio == pytest.approx(0.5 + 0.25 * RELAX)
    # A drift before any gap is measured has no budget to compare with: held.
    held = AsyncRatioController(_settings())
    held.update(drift=1.0, gap=None)
    assert held.ratio == 0.5 and held.gap is None


def test_the_gap_is_an_ema():
    control = AsyncRatioController(_settings())
    control.update(None, 0.01)
    control.update(None, 0.02)
    assert control.gap == pytest.approx(0.01 + 0.1 * 0.01)


@pytest.mark.parametrize("drift", [0.0, 1e-4, 0.009, 0.011, 0.05, 10.0, float("inf")])
def test_the_ratio_stays_in_its_bounds(drift):
    control = AsyncRatioController(_settings())
    for b in range(200):
        control.update(drift if b % 3 else None, 0.005)
        assert 0.1 <= control.ratio <= 1.0
    if drift >= 0.05:
        assert control.ratio < 0.3
    if drift <= 0.009:
        assert control.ratio == 1.0


def test_a_zero_gap_still_decides():
    control = AsyncRatioController(_settings())
    control.update(0.01, 0.0)
    assert control.ratio == pytest.approx(0.25)
    control.update(0.0, 0.0)
    assert control.ratio == pytest.approx(0.5)


def test_step_averages_every_ranks_measurements_and_clears_them():
    control = AsyncRatioController(_settings())
    control.record_drift(0.02)
    control.record_gap(0.005)
    control.record_drift(float("nan"))  # never poisons the sums
    local = control.take_pending()
    assert local == [0.02, 1, 0.005, 1] and control.take_pending() == [0.0, 0, 0.0, 0]
    control.step([local, [0.0, 1, 0.005, 1]])  # mean drift 0.01, mean gap 0.005: at the budget
    assert control.ratio == pytest.approx(0.5)


def _auto_host(monkeypatch, drift: float, gap: float = 0.005):
    """The online trainer's prefetch path under ``auto``: TRL's build logs a gap, and each step's loss forward records
    ``drift`` between the trained weights and the round's sampling weights."""
    host, server, origin, scored = _host(monkeypatch)
    host._prefetch_async_ratio = "auto"
    host._async_control = AsyncRatioController(_settings())
    host.vllm_importance_sampling_correction = True
    build = GRPOTrainer._generate_and_score_completions

    def build_logging_a_gap(self, inputs):
        self._metrics["train"][SAMPLING_LOGP_GAP_KEY].append(gap)
        return build(self, inputs)

    monkeypatch.setattr(GRPOTrainer, "_generate_and_score_completions", build_logging_a_gap)
    return host, server, origin, scored


def _run(host, origin, server, steps: int, drift: float):
    batches = [[{"prompt": (step, row), "batch": step} for row in range(GENERATIONS)] for step in range(steps)]
    host._lookahead_loader = LookaheadLoader(batches, 1)
    batch_iter = iter(host._lookahead_loader)
    for step in range(steps):
        DistributedOnlineGRPOTrainer._generate_and_score_completions(host, next(batch_iter))
        assert _version(host.model, origin) == step and not host._behavior_live
        mask = torch.ones(1, 4)
        host._record_drift(torch.full((1, 4), drift), torch.zeros(1, 4), mask)  # the loss forward
        with torch.no_grad():
            for param in host.model.parameters():
                param.add_(1.0)
        host.state.global_step += 1
        server.trained[step].set()


@pytest.mark.parametrize(("drift", "falls"), [(0.05, True), (0.002, False)])
def test_the_trainer_follows_the_controller(monkeypatch, drift, falls):
    host, server, origin, scored = _auto_host(monkeypatch, drift)
    steps = 40
    _run(host, origin, server, steps, drift)
    metrics = host._metrics["train"]
    early = [bool(a) for a in metrics["prefetch/async"]]
    ratios = metrics["prefetch/async_ratio"]
    assert len(ratios) == steps and all(0.1 <= r <= 1.0 for r in ratios)
    assert metrics["prefetch/drift_budget"] and all(b == pytest.approx(0.01) for b in metrics["prefetch/drift_budget"])
    # Replay: the decision at boundary b (taken as round b is received, deciding whether round b+1 is early) reads
    # round b-1's gap, and its drift only if round b-1 was early: round b's own are measured after it.
    replica = AsyncRatioController(_settings())
    expected_early = [False]  # the first round is cold
    for b in range(steps - 1):
        replica.update(drift if b and expected_early[b - 1] else None, 0.005 if b else None)
        expected_early.append(replica.advance())
    assert early == expected_early
    # Each round sampled by the version before (early) or its own (on-policy), and scored under it.
    sampled = [s - 1 if early[s] else s for s in range(steps)]
    assert [s["sampled_by"] for s in scored] == [{v} for v in sampled]
    assert [s["scored_under"] for s in scored] == sampled
    assert server.requests == steps and host._prefetch_job is None
    if falls:
        # Held low, probing back up between early rounds: about one round in five early.
        assert sum(ratios[-20:]) / 20 < 0.4 and 0 < sum(early[-20:]) <= 8
    else:
        assert ratios[-1] == 1.0 and all(early[-10:])


def test_auto_counts_policy_pushes_for_the_online_head():
    host = object.__new__(DistributedOnlineGRPOTrainer)
    host._prefetch, host._prefetch_async_ratio = True, "auto"
    host._async_control = AsyncRatioController()
    counts = []
    for step in [0, 1, 3, 5]:
        host.state = types.SimpleNamespace(global_step=step)
        counts.append(host._draft_push_count())
    assert counts == [0, 1, 2, 3]


def test_auto_is_refused_without_the_gap_it_budgets_by():
    host = object.__new__(DistributedOnlineGRPOTrainer)
    host._prefetch, host._skips_logprob_pass = True, False
    host._async_control = AsyncRatioController()
    host.vllm_importance_sampling_correction = False
    host.parallelism_config = types.SimpleNamespace(is_tp_mode=False, is_expert_tp_mode=False, is_cp_mode=False)
    with pytest.raises(ValueError, match="vllm_importance_sampling_correction"):
        DistributedOnlineGRPOTrainer._refuse_unservable_prefetch(host)
    host.vllm_importance_sampling_correction = True
    DistributedOnlineGRPOTrainer._refuse_unservable_prefetch(host)


WORLD = 2


def _deciding_rank(rank: int) -> None:
    """Each rank measures a different drift and gap; the decision gathers both, so both ranks take the same branch."""
    host = object.__new__(DistributedOnlineGRPOTrainer)
    host._async_control = AsyncRatioController(_settings())
    host._metrics = {"train": collections.defaultdict(list)}
    host._prefetch_rounds = 0
    host.accelerator = types.SimpleNamespace(num_processes=WORLD, process_index=rank)
    generator = torch.Generator().manual_seed(rank)
    decisions = []
    for _ in range(60):
        for _ in range(1 + rank):  # unequal micro-batch counts per rank
            host._async_control.record_drift(torch.rand((), generator=generator).item() * 0.03)
        host._async_control.record_gap(0.004 + 0.002 * rank)
        decisions.append((host._next_round_early(), host._async_control.ratio, host._async_control.gap))
        host._prefetch_rounds += 1
    every = [None] * WORLD
    dist.all_gather_object(every, decisions)
    assert every[0] == every[1]
    assert host._metrics["train"]["prefetch/async_ratio"] == [ratio for _, ratio, _ in decisions]


def test_every_rank_takes_the_same_decision():
    run_gloo_ranks(_deciding_rank, WORLD)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
