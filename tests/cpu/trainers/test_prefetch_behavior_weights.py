"""The prefetch behaviour copy and swap touch trained parameters only: frozen ones (a LoRA base) are identical
across policy versions and are never cloned."""

import types
from collections import defaultdict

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
    stub = types.SimpleNamespace(_metrics={"train": defaultdict(list)})
    now = torch.tensor([[0.2, -0.4, 9.0], [0.0, 0.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    _TRAINER._record_drift(stub, now, torch.zeros(2, 3), mask)
    assert abs(stub._metrics["train"]["prefetch/drift_mean"][0] - 0.3) < 1e-6
    assert abs(stub._metrics["train"]["prefetch/drift_max"][0] - 0.4) < 1e-6
