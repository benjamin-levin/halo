"""The opt-in shape warm-up (HALO_SHAPE_WARMUP) leaves parameters, gradients, RNG streams, the draft head's capture and
the train metrics as it found them; the memory log (HALO_MEM_LOG) is a no-op without CUDA."""

import random
import types
from collections import defaultdict

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from halo.trainers.grpo import online, shape_warmup

_TRAINER = online.DistributedOnlineGRPOTrainer


class _Term:
    """The online draft term's surface the warm-up touches: a capture flushed on the policy's logits."""

    def __init__(self):
        self._queue: list = []
        self._pending = None

    @property
    def queued(self) -> int:
        return len(self._queue)

    def _flush(self, target_logits):
        self._queue.append(target_logits)

    def _disarm(self):
        pass


class _Stub:
    """The trainer surface run_shape_warmup reads, with the real ``_warm_scoring_pass``."""

    _warm_scoring_pass = _TRAINER._warm_scoring_pass

    def __init__(self, model, term=None, prompt=6, completion=5):
        self.model = model
        self.args = types.SimpleNamespace(per_device_train_batch_size=2, max_completion_length=completion)
        self.max_prompt_length = prompt  # the script's argument, not TRL's config
        self.accelerator = types.SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m)
        self._metrics = {"train": defaultdict(list)}
        self._metrics["train"]["reward"].append(0.5)
        self._online_draft = types.SimpleNamespace(term=term) if term is not None else None
        self.calls: list[tuple] = []

    def _finish_fsdp2_backward(self, model):
        pass

    def _get_per_token_logps_and_entropies(
        self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, compute_entropy=False, **kwargs
    ):
        self.calls.append(
            (tuple(input_ids.shape), logits_to_keep, torch.is_grad_enabled(), model.training, compute_entropy)
        )
        self._metrics["train"]["scorer/extra"].append(1.0)
        torch.rand(3)  # the scorer drawing from the global stream must not move it for the run
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -logits_to_keep - 1 : -1]
        targets = input_ids[:, -logits_to_keep:, None]
        return logits.log_softmax(-1).gather(-1, targets).squeeze(-1), None, None


def _tiny_model():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attention_dropout=0.5,  # train-mode dropout draws from the RNG
    )
    return LlamaForCausalLM(config)


def test_warmup_leaves_params_grads_rng_and_metrics_unchanged():
    model = _tiny_model()
    model.eval()
    stub = _Stub(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    torch.manual_seed(3)
    expected = torch.rand(4)
    torch.manual_seed(3)

    seconds = shape_warmup.run_shape_warmup(stub, stub.max_prompt_length)

    assert seconds >= 0
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name]), name
        assert p.grad is None, name
    assert torch.equal(torch.rand(4), expected)  # the next draw is the one the run would have made
    assert not model.training  # mode restored
    assert dict(stub._metrics["train"]) == {"reward": [0.5]}
    # One grad pass at the loss forward's shape, then one no-grad pass, both in train mode, rows x (prompt + completion).
    assert stub.calls == [((2, 11), 5, True, True, True), ((2, 11), 5, False, True, False)]


def test_warmup_rng_restored_exactly():
    model = _tiny_model()
    stub = _Stub(model)
    torch.manual_seed(11)
    state = torch.get_rng_state()
    py, npy = random.getstate(), np.random.get_state()
    shape_warmup.run_shape_warmup(stub, stub.max_prompt_length)
    assert torch.equal(torch.get_rng_state(), state)
    assert random.getstate() == py
    for now, before in zip(np.random.get_state(), npy, strict=True):
        assert np.array_equal(now, before) if isinstance(now, np.ndarray) else now == before


def test_warmup_drops_the_draft_capture_and_restores_the_flush():
    model = _tiny_model()
    term = _Term()
    model.lm_head.register_forward_hook(lambda _m, _a, out: term._flush(out) if torch.is_grad_enabled() else None)
    term._queue.append("earlier")
    stub = _Stub(model, term=term)
    shape_warmup.run_shape_warmup(stub, stub.max_prompt_length)
    assert term._queue == ["earlier"]
    assert "_flush" not in vars(term)  # the class's method again
    model(input_ids=torch.zeros(1, 3, dtype=torch.long)).logits.sum()
    assert term.queued == 2  # a later training forward is captured as before


def test_warmup_refuses_an_unsized_config():
    stub = _Stub(_tiny_model(), prompt=None)
    with pytest.raises(ValueError, match="max_prompt_length"):
        shape_warmup.run_shape_warmup(stub, stub.max_prompt_length)


def test_callback_logs_wall_time_once():
    stub = _Stub(_tiny_model())
    callback = shape_warmup.ShapeWarmupCallback(stub, stub.max_prompt_length)
    callback.on_train_begin(None, None, None)
    callback.on_train_begin(None, None, None)
    assert len(stub._metrics["train"][shape_warmup.WARMUP_KEY]) == 1
    assert len(stub.calls) == 2


def test_memory_log_is_a_noop_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    metrics = defaultdict(list)
    callback = shape_warmup.MemoryLogCallback(metrics)
    callback.on_train_begin(None, None, None)
    callback.on_step_end(None, None, None)
    assert dict(metrics) == {}


def _installable():
    stub = _Stub(_tiny_model())
    first = object()
    stub.callback_handler = types.SimpleNamespace(callbacks=[first])
    stub.add_callback = stub.callback_handler.callbacks.append
    return stub, first


def test_install_does_nothing_unset(monkeypatch):
    monkeypatch.delenv(shape_warmup.WARMUP_ENV, raising=False)
    monkeypatch.delenv(shape_warmup.MEM_LOG_ENV, raising=False)
    stub, first = _installable()
    shape_warmup.install_from_env(stub, stub.max_prompt_length)
    assert stub.callback_handler.callbacks == [first]


def test_install_puts_the_warmup_first_and_the_memory_log_last(monkeypatch):
    monkeypatch.setenv(shape_warmup.WARMUP_ENV, "1")
    monkeypatch.setenv(shape_warmup.MEM_LOG_ENV, "1")
    stub, first = _installable()
    shape_warmup.install_from_env(stub, stub.max_prompt_length)
    callbacks = stub.callback_handler.callbacks
    assert isinstance(callbacks[0], shape_warmup.ShapeWarmupCallback)
    assert callbacks[1] is first
    assert isinstance(callbacks[2], shape_warmup.MemoryLogCallback)
