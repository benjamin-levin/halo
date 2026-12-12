"""The prefetch behaviour copy and swap touch trained parameters only: frozen ones (a LoRA base) are identical
across policy versions and are never cloned."""

import types
from collections import defaultdict

import pytest
import torch

from halo.trainers.grpo import online

_TRAINER = online.DistributedOnlineGRPOTrainer


def _stub():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    model[0].requires_grad_(False)
    stub = types.SimpleNamespace(model=model, _behavior_weights=None, _behavior_live=False)
    stub._trainable_parameters = lambda: _TRAINER._trainable_parameters(stub)
    return stub


def test_behavior_copy_holds_trainable_parameters_only():
    stub = _stub()
    stub._behavior_weights = [p.detach().clone() for p in stub._trainable_parameters()]
    assert len(stub._behavior_weights) == 2  # weight and bias of the unfrozen layer only


def test_restore_round_trips_trainable_and_leaves_frozen():
    stub = _stub()
    frozen_before = stub.model[0].weight.detach().clone()
    behavior = [torch.full_like(p, 7.0) for p in stub._trainable_parameters()]
    trained = [p.detach().clone() for p in stub._trainable_parameters()]
    stub._behavior_weights, stub._behavior_live = behavior, True
    _TRAINER._restore_current_weights(stub)
    for p in stub._trainable_parameters():
        assert torch.all(p == 7.0)
    assert torch.equal(stub.model[0].weight, frozen_before)
    assert all(not torch.equal(t, p) for t, p in zip(trained, stub._trainable_parameters(), strict=True))


def test_drift_metric_is_mean_and_max_abs_gap_over_loss_tokens():
    stub = types.SimpleNamespace(_metrics={"train": defaultdict(list)}, _async_control=None)
    now = torch.tensor([[0.2, -0.4, 9.0], [0.0, 0.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    _TRAINER._record_drift(stub, now, torch.zeros(2, 3), mask)
    assert abs(stub._metrics["train"]["prefetch/drift_mean"][0] - 0.3) < 1e-6
    assert abs(stub._metrics["train"]["prefetch/drift_max"][0] - 0.4) < 1e-6


def _batches(count: int, group: int, seed: int = 7):
    """A seeded loader's output as TRL's sampler makes it: each batch of prompts repeated ``group`` times in a row."""
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).tolist()
    return [[{"prompt": f"p{i}"}] for i in order for _ in range(group)]


def test_lookahead_shows_the_next_batch_wherever_in_a_group_it_is_asked():
    loader = online.LookaheadLoader(_batches(3, 4), 4)
    first = next(iter(loader))
    assert loader.next_group_head() != first
    seen = [first] + [next(loader) for _ in range(11)]
    assert [b[0]["prompt"] for b in seen[::4]] == [b[0]["prompt"] for b in _batches(3, 4)[::4]]
    assert loader.next_group_head() is None


def test_prefetch_trains_each_steps_own_batch_and_generates_none_twice():
    group, steps = 4, 6
    loader = online.LookaheadLoader(_batches(steps, group), group)
    launched = []
    stub = types.SimpleNamespace(
        _prefetch_job=None,
        _prefetch_prompt_ids=None,
        _lookahead_loader=loader,
        _behavior_live=False,
        _metrics={"train": defaultdict(list)},
        _tokenize_prompts=lambda prompts: ([[p] for p in prompts],),
        _prefetch_rounds=0,
        _prefetch_async_ratio=1.0,
        _async_control=None,
        _prefetch_offload=False,
    )
    stub._keep_behavior_weights = lambda: _TRAINER._keep_behavior_weights(stub)
    stub._next_round_early = lambda: _TRAINER._next_round_early(stub)
    stub.model = torch.nn.Linear(1, 1)
    stub._behavior_weights = [p.detach().clone() for p in stub.model.parameters()]
    stub._trainable_parameters = lambda: [p for p in stub.model.parameters() if p.requires_grad]

    class Done:
        def join(self):
            pass

    def launch(prompt_ids, num_generations):
        if prompt_ids is None:  # past the last batch: nothing to request, as _launch_round
            return
        launched.append(prompt_ids[0][0])
        stub._prefetch_job = (Done(), {"output": {"completion_ids": [], "logprobs": []}, "seconds": 0.0})
        stub._prefetch_prompt_ids = prompt_ids

    stub._launch_round = launch
    stub.accelerator = types.SimpleNamespace(num_processes=1, process_index=0)
    stub._receive_round = lambda: _TRAINER._receive_round(stub)
    trained = []
    it = iter(loader)
    for _ in range(steps):
        micro = [next(it) for _ in range(group)]  # the trainer pulls a step's micro-batches before generating
        prompt_ids = [[row["prompt"]] for row in micro[0]]
        _TRAINER._take_prefetched_round(stub, prompt_ids, 1)
        trained.append(micro[0][0]["prompt"])
    sync = [b[0]["prompt"] for b in _batches(steps, group)[::group]]
    assert trained == sync
    assert launched[:steps] == sync  # each batch rolled out once, in the sync order
    assert len(launched) == steps and len(set(launched)) == steps


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
