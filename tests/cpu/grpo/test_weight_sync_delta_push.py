#!/usr/bin/env python
"""The delta weight push (HALO_WEIGHT_SYNC_DELTA_PUSH): after a full push, a merged-LoRA push sends only the blocks its
folds can move, and an engine that rebuilds a partly loaded module from uninitialized storage, as vLLM 0.32's layerwise
reload does, then holds exactly what a full push of the same weights would leave."""

from __future__ import annotations

import re

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.trainers.grpo.rollout import weight_push
from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync.delta_push import DELTA_PUSH_ENV, fingerprint, plan_delta, push_block, resolve_delta_push_mode
from tests.common.weight_sync import ep_model, gathering_on_the_host, pushed_values

# vLLM's fused modules: the engine counts their sources together.
_FUSED = ((re.compile(r"\.(q|k|v)_proj$"), ".qkv_proj"), (re.compile(r"\.(gate|up)_proj$"), ".gate_up_proj"))


def _engine_module(name: str) -> str:
    module = name.rpartition(".")[0]
    for pattern, fused in _FUSED:
        module = pattern.sub(fused, module)
    return module


class _Engine:
    """Holds a tensor per hub name and takes an update as vLLM's layerwise reload does: a module that received some of
    its tensors but not all gets the rest from uninitialized storage (NaN here), one that received none keeps them."""

    def __init__(self):
        self.held: dict[str, torch.Tensor] = {}
        self.pushes: list[list[str]] = []
        self.token = 1
        self.fail_next_finish = False
        self.reform_during_finish = False
        self._incoming: dict[str, torch.Tensor] = {}

    def delta_push_token(self) -> int:
        return self.token

    def scope_co_load_groups(self, module_names) -> None:
        pass

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        self._incoming[name] = weights.detach().clone()

    def abort_weight_update(self) -> None:
        self._incoming = {}

    def finish_weight_update(self) -> None:
        if self.fail_next_finish:
            self.fail_next_finish = False
            raise RuntimeError("the engine went away")
        if self.reform_during_finish:
            self.reform_during_finish = False
            self.token += 1
        touched = {_engine_module(name) for name in self._incoming}
        for name, tensor in self.held.items():
            if name not in self._incoming and _engine_module(name) in touched:
                self.held[name] = torch.full_like(tensor, float("nan"))
        self.held.update(self._incoming)
        self.pushes.append(list(self._incoming))
        self._incoming = {}

    def score_completion_logprobs(self, prompt_ids: list[int], completion_ids: list[int]) -> list[float]:
        total = sum(tensor.double().sum().item() for tensor in self.held.values())
        return [total + token for token in completion_ids]


# (family, LoRA targets, what must ride with them): q/v alone still send k and o, the qkv module's other sources.
_POLICIES = {
    "gemma4_text": ["q_proj", "v_proj"],
    "gpt_oss": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def _policy(family: str):
    return get_peft_model(ep_model(family), LoraConfig(r=2, target_modules=_POLICIES[family]))


@torch.no_grad()
def _step(model) -> None:
    """What an optimizer step does to a LoRA policy: only the adapters move."""
    for name, param in model.named_parameters():
        if "lora_B" in name:
            param.add_(torch.randn_like(param) * 0.05)


def _matches_a_full_push(engine: _Engine, model) -> None:
    expected = pushed_values(model)
    assert engine.held.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(engine.held[name], tensor), name


@pytest.fixture
def delta_on(monkeypatch):
    monkeypatch.setenv(DELTA_PUSH_ENV, "on")
    with gathering_on_the_host():
        yield


@pytest.mark.parametrize(
    ("name", "block"),
    [
        ("model.layers.3.self_attn.q_proj.weight", "model.layers.3.self_attn"),
        ("model.layers.3.self_attn.sinks", "model.layers.3.self_attn"),
        ("model.layers.3.mlp.experts.0.gate_proj.weight", "model.layers.3.mlp"),
        ("model.layers.3.input_layernorm.weight", "model.layers.3.input_layernorm"),
        ("model.layers.3.layer_scalar", "model.layers.3"),
        ("model.embed_tokens.weight", "model.embed_tokens"),
        ("lm_head.weight", "lm_head"),
    ],
)
def test_a_tensor_rides_with_the_block_under_its_layer(name, block):
    assert push_block(name) == block


def test_the_mode_parses(monkeypatch):
    for raw, mode in (("", "off"), ("0", "off"), ("1", "on"), ("On", "on"), ("audit", "audit")):
        monkeypatch.setenv(DELTA_PUSH_ENV, raw)
        assert resolve_delta_push_mode() == mode
    monkeypatch.setenv(DELTA_PUSH_ENV, "sometimes")
    with pytest.raises(ValueError, match=DELTA_PUSH_ENV):
        resolve_delta_push_mode()


def test_a_fingerprint_sees_one_bit_and_wraps_alike():
    big = torch.full((1 << 12,), 3.0e38, dtype=torch.float32)  # words whose int32 sum wraps
    odd = torch.arange(3, dtype=torch.bfloat16)
    before = fingerprint([("big", big), ("odd", odd)])
    assert before == fingerprint([("big", big.clone()), ("odd", odd.clone())])
    for name, tensor in (("big", big), ("odd", odd)):
        bumped = tensor.clone()
        bumped.view(torch.int16)[-1] += 1
        assert fingerprint([(name, bumped)])[name] != before[name]


@pytest.mark.parametrize("family", sorted(_POLICIES))
def test_the_first_push_is_full_and_later_ones_send_the_attention_blocks_alone(delta_on, family):
    model = _policy(family)
    engine = _Engine()
    full = pushed_values(model)

    sync_weights_to_client(model, engine, True, True)
    _step(model)
    stepped = pushed_values(model)
    sync_weights_to_client(model, engine, True, True)

    first, delta = engine.pushes
    assert sorted(first) == sorted(full)
    moved = {name for name in full if not torch.equal(full[name], stepped[name])}
    assert moved and moved <= set(delta)
    assert {name for name in full if ".self_attn." in name} == set(delta)
    _matches_a_full_push(engine, model)


def test_a_delta_gathers_no_expert(delta_on, monkeypatch):
    model = _policy("gemma4_text")
    engine = _Engine()
    sync_weights_to_client(model, engine, True, True)
    gathers = []
    start = EPGatherMixin.start_gather_expert_state_dict

    def counted(self, **kwargs):
        gathers.append(self)
        return start(self, **kwargs)

    monkeypatch.setattr(EPGatherMixin, "start_gather_expert_state_dict", counted)
    _step(model)
    sync_weights_to_client(model, engine, True, True)

    assert not gathers
    assert not [name for name in engine.pushes[-1] if "experts" in name]


def test_off_by_default_every_push_is_full(monkeypatch):
    monkeypatch.delenv(DELTA_PUSH_ENV, raising=False)
    model = _policy("gemma4_text")
    engine = _Engine()
    with gathering_on_the_host():
        for _ in range(2):
            sync_weights_to_client(model, engine, True, True)
            _step(model)
        assert engine.pushes[0] == engine.pushes[1]


def test_a_frozen_tensor_that_moved_forces_a_full_push(delta_on):
    model = _policy("gemma4_text")
    engine = _Engine()
    sync_weights_to_client(model, engine, True, True)
    norm = next(param for name, param in model.named_parameters() if name.endswith("model.norm.weight"))
    with torch.no_grad():
        norm.add_(1.0)

    sync_weights_to_client(model, engine, True, True)

    assert sorted(engine.pushes[1]) == sorted(engine.pushes[0])
    _matches_a_full_push(engine, model)


def test_a_new_transport_forces_a_full_push(delta_on):
    model = _policy("gemma4_text")
    engine = _Engine()
    sync_weights_to_client(model, engine, True, True)
    engine.token += 1  # a reconnect: the engine may hold its launch weights
    _step(model)

    sync_weights_to_client(model, engine, True, True)

    assert sorted(engine.pushes[1]) == sorted(engine.pushes[0])


def test_a_transport_reformed_during_a_delta_repeats_it_in_full(delta_on):
    model = _policy("gemma4_text")
    engine = _Engine()
    sync_weights_to_client(model, engine, True, True)
    _step(model)
    engine.reform_during_finish = True

    sync_weights_to_client(model, engine, True, True)

    assert len(engine.pushes) == 3
    assert len(engine.pushes[1]) < len(engine.pushes[2]) == len(engine.pushes[0])
    _matches_a_full_push(engine, model)


def test_a_failed_push_forces_a_full_one_after(delta_on):
    model = _policy("gemma4_text")
    engine = _Engine()
    sync_weights_to_client(model, engine, True, True)
    _step(model)
    engine.fail_next_finish = True
    with pytest.raises(RuntimeError, match="went away"):
        sync_weights_to_client(model, engine, True, True)

    sync_weights_to_client(model, engine, True, True)

    assert sorted(engine.pushes[-1]) == sorted(engine.pushes[0])
    _matches_a_full_push(engine, model)


def test_the_audit_passes_an_exact_delta(monkeypatch):
    monkeypatch.setenv(DELTA_PUSH_ENV, "audit")
    model = _policy("gemma4_text")
    engine = _Engine()
    with gathering_on_the_host():
        sync_weights_to_client(model, engine, True, True)
        _step(model)
        sync_weights_to_client(model, engine, True, True)
        _matches_a_full_push(engine, model)

    full, delta, audit = engine.pushes
    assert len(delta) < len(full) == len(audit)


def test_the_audit_catches_a_delta_that_splits_an_engine_module(monkeypatch):
    """A plan that left k_proj behind its q_proj and v_proj: the engine rebuilds qkv_proj from garbage."""
    monkeypatch.setenv(DELTA_PUSH_ENV, "audit")

    def without_k(*args, **kwargs):
        plan = plan_delta(*args, **kwargs)
        return type(plan)(plan.blocks, frozenset(name for name in plan.sent if ".k_proj." not in name))

    monkeypatch.setattr(weight_push, "plan_delta", without_k)
    model = _policy("gemma4_text")
    engine = _Engine()
    with gathering_on_the_host():
        sync_weights_to_client(model, engine, True, True)
        _step(model)
        with pytest.raises(RuntimeError, match="from a full push"):
            sync_weights_to_client(model, engine, True, True)


def test_a_policy_whose_every_block_trains_pushes_in_full(delta_on):
    """Full fine-tuning: no frozen block to leave behind."""
    model = ep_model("gemma4_text")
    engine = _Engine()
    for _ in range(2):
        sync_weights_to_client(model, engine, True, True)

    assert weight_push._delta_plan(model, fold_adapters=True, precision="bf16") is None
    assert sorted(engine.pushes[1]) == sorted(engine.pushes[0])
