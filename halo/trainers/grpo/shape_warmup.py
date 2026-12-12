"""Opt-in diagnostics for the online GRPO trainer, read from the launch environment (both off by default):

- ``HALO_SHAPE_WARMUP=1``: before step 1, one collective train-mode forward and backward of the policy at the run's
  worst-case shape (``per_device_train_batch_size`` x ``max_prompt_length + max_completion_length``, dummy ids, full
  mask) through the trainer's own scorer, then one no-grad forward at the same shape, so the allocator and the
  kernels see the peak shape outside the measured steps. No optimizer step: the gradients are dropped, the RNG streams
  restored, the online draft head's capture discarded and no metric of the passes kept.
- ``HALO_MEM_LOG=1``: per step ``mem/max_reserved_gib``, ``mem/max_allocated_gib`` (peaks since the last step) and
  the deltas of the allocator's ``num_alloc_retries`` / ``num_device_alloc`` / ``num_device_free``, each the max over
  ranks. A no-op without CUDA.

:func:`install_from_env` adds the callbacks to a built trainer."""

from __future__ import annotations

import contextlib
import logging
import os
import random
import time
from collections.abc import Iterator

import numpy as np
import torch
import torch.distributed as dist
from transformers import TrainerCallback

from halo.models.moe.balancing import iter_balancing_routers
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

WARMUP_ENV = "HALO_SHAPE_WARMUP"
MEM_LOG_ENV = "HALO_MEM_LOG"
MEM_PREFIX = "mem/"
WARMUP_KEY = f"{MEM_PREFIX}shape_warmup_s"
_GIB = 1024**3
# Allocator counters logged as per-step deltas: memory_stats() key -> metric.
_COUNTERS = {
    "num_alloc_retries": f"{MEM_PREFIX}alloc_retries",
    "num_device_alloc": f"{MEM_PREFIX}num_device_alloc",
    "num_device_free": f"{MEM_PREFIX}num_device_free",
}


def env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def warmup_shape(args, max_prompt_length: int | None) -> tuple[int, int, int]:
    """(rows, width, logits_to_keep) of the worst-case scoring call: one micro-batch of full-length rows. The prompt
    bound is the script's ``max_prompt_length`` (TRL's config has none; the script drops longer prompts)."""
    prompt = max_prompt_length
    completion = getattr(args, "max_completion_length", None)
    if not prompt or not completion:
        raise ValueError(
            f"{WARMUP_ENV}=1 sizes the warm-up from max_prompt_length and max_completion_length, and this config "
            f"sets {prompt!r} and {completion!r}."
        )
    return int(args.per_device_train_batch_size), int(prompt) + int(completion), int(completion)


def _rng_state(device: torch.device) -> dict:
    state = {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
    if device.type == "cuda":
        # This rank's device only: get_rng_state_all() would open a context on every visible GPU.
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


@contextlib.contextmanager
def _draft_capture_discarded(trainer) -> Iterator[None]:
    """The online draft head captures every grad-enabled train-mode forward of the policy (its forward hooks, which
    stay registered) and queues or trains on it: inside the block a finished capture is dropped instead, so the head
    never sees the dummy rows."""
    term = getattr(getattr(trainer, "_online_draft", None), "term", None)
    if term is None:
        yield
        return
    queued = term.queued
    term._flush = lambda *_args, **_kwargs: setattr(term, "_pending", None)
    try:
        yield
    finally:
        del term._flush  # back to the class's method
        term._pending = None
        term._disarm()
    if term.queued != queued:
        raise RuntimeError(f"the shape warm-up queued {term.queued - queued} draft capture(s)")


@contextlib.contextmanager
def _metrics_kept(trainer) -> Iterator[None]:
    """Whatever the scorer appends to the train metrics during the block is dropped."""
    metrics = getattr(trainer, "_metrics", {}).get("train")
    if metrics is None:
        yield
        return
    lengths = {key: len(values) for key, values in metrics.items()}
    try:
        yield
    finally:
        for key in list(metrics):
            if key not in lengths:
                del metrics[key]
            else:
                del metrics[key][lengths[key] :]


def _vocab_size(trainer) -> int:
    config = trainer.accelerator.unwrap_model(trainer.model).config
    config = config.get_text_config() if hasattr(config, "get_text_config") else config
    return int(config.vocab_size)


def run_shape_warmup(trainer, max_prompt_length: int | None) -> float:
    """COLLECTIVE (every rank runs the same shapes). The warm-up's wall seconds. Leaves the parameters, the
    optimizer, the RNG streams, the draft head and the train metrics as it found them, and no gradient behind."""
    model = trainer.model
    device = trainer.accelerator.device
    rows, width, keep = warmup_shape(trainer.args, max_prompt_length)
    # A private generator: the global streams are not drawn from (and are restored anyway).
    ids = torch.randint(0, _vocab_size(trainer), (rows, width), generator=torch.Generator().manual_seed(0))
    ids = ids.to(device)
    rng = _rng_state(device)
    timers = getattr(trainer, "_phase_timers", None)
    start = time.perf_counter()
    try:
        with (
            timers.suspended() if timers is not None else contextlib.nullcontext(),
            _draft_capture_discarded(trainer),
            _metrics_kept(trainer),
        ):
            # Train-mode forward + backward through the trainer's own scorer (the loss forward's shape), gradients
            # dropped and the routers' expert loads reset by it; ends on a barrier.
            trainer._warm_scoring_pass(ids, keep, compute_entropy=True)
            # The old-policy pass's shape: no grad, train mode, one micro-batch.
            was_training = model.training
            model.train()
            try:
                with torch.no_grad():
                    trainer._get_per_token_logps_and_entropies(
                        model, ids, torch.ones_like(ids), keep, batch_size=rows, compute_entropy=False
                    )
            finally:
                model.train(was_training)
                for router in iter_balancing_routers(model):
                    router.expert_load_counter = None
            model.zero_grad(set_to_none=True)
            del ids
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            barrier()
    finally:
        _restore_rng(rng, device)
    return time.perf_counter() - start


class ShapeWarmupCallback(TrainerCallback):
    """Runs :func:`run_shape_warmup` once at train begin. Install it ahead of the phase timers' callback (index 0), so
    the warm-up lands before their run clock starts and outside step 1's wall."""

    def __init__(self, trainer, max_prompt_length: int | None):
        self._trainer = trainer
        self._max_prompt_length = max_prompt_length
        self.seconds: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        if self.seconds is not None:
            return
        self.seconds = run_shape_warmup(self._trainer, self._max_prompt_length)
        rows, width, keep = warmup_shape(self._trainer.args, self._max_prompt_length)
        reserved = torch.cuda.max_memory_reserved() / _GIB if torch.cuda.is_available() else 0.0
        if is_global_main_process():
            logger.info(
                f"HALO shape warm-up: {self.seconds:.2f} s, rows={rows} width={width} keep={keep}, "
                f"max_reserved {reserved:.2f} GiB (rank 0)"
            )
        metrics = getattr(self._trainer, "_metrics", {}).get("train")
        if metrics is not None:
            metrics[WARMUP_KEY].append(self.seconds)  # rides on step 1's log


def _world_max(values: list[float]) -> list[float]:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return values
    tensor = torch.tensor(values, dtype=torch.float64, device=torch.device("cuda", torch.cuda.current_device()))
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()


class MemoryLogCallback(TrainerCallback):
    """COLLECTIVE at each step end under CUDA (a max over ranks). Appends the step's allocator peaks and counter
    deltas to ``metrics`` (the trainer's train metrics, averaged into the step's log), then resets the peaks, so each
    step's window runs from the last step's end to its own."""

    def __init__(self, metrics: dict[str, list]):
        self._metrics = metrics
        self._base: dict[str, int] | None = None

    def _mark(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        stats = torch.cuda.memory_stats()
        self._base = {key: int(stats[key]) for key in _COUNTERS if key in stats}

    def on_train_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            self._mark()

    def on_step_end(self, args, state, control, **kwargs):
        if self._base is None or not torch.cuda.is_available():
            return
        stats = torch.cuda.memory_stats()
        names = [f"{MEM_PREFIX}max_reserved_gib", f"{MEM_PREFIX}max_allocated_gib"]
        values = [stats.get("reserved_bytes.all.peak", 0) / _GIB, stats.get("allocated_bytes.all.peak", 0) / _GIB]
        for key, base in self._base.items():
            names.append(_COUNTERS[key])
            values.append(float(int(stats.get(key, base)) - base))
        for name, value in zip(names, _world_max(values), strict=True):
            self._metrics[name].append(value)
        self._mark()


def install_from_env(trainer, max_prompt_length: int | None) -> None:
    """Add the callbacks the environment asks for; nothing when neither variable is set."""
    if env_on(WARMUP_ENV):
        warmup_shape(trainer.args, max_prompt_length)  # refuse an unsized config before the run starts
        trainer.callback_handler.callbacks.insert(0, ShapeWarmupCallback(trainer, max_prompt_length))
    if env_on(MEM_LOG_ENV):
        trainer.add_callback(MemoryLogCallback(trainer._metrics["train"]))
