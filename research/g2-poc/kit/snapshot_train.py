"""The online-GRPO trainer, unchanged, plus snapshots of the online draft head for the replay test: at each policy push
whose step is in ``G2_SNAP_STEPS`` (the head pushed alongside policy checkpoint-<step>), the head is written as a vLLM
EAGLE-3 checkpoint directory under ``G2_SNAP_DIR/head-<step>``: the original checkpoint's files with the trained
tensors replacing its own (bf16, as the push sends them), so every other key (d2t, t2d, ...) stays as released.

    torchrun --nproc_per_node=1 snapshot_train.py <config.yaml> [trainer args...]   # env: G2_SNAP_STEPS, G2_SNAP_DIR,
                                                                                     #      G2_HEAD, G2_HEAD_REV
Launched from /workspace (the trainer's cwd); the trainer script itself runs as __main__ with the same argv.
"""

from __future__ import annotations

import os
import runpy
import shutil
import sys
from pathlib import Path

TRAINER = "scripts/training/grpo/online.py"


def save_head(head, source_dir: Path, out_dir: Path) -> Path:
    """``head``'s trained tensors over a copy of the checkpoint at ``source_dir``, written to ``out_dir``."""
    from safetensors.torch import load_file, save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    for path in source_dir.iterdir():
        if path.is_file() and path.name != "model.safetensors":
            shutil.copy(path, out_dir / path.name)
    state = load_file(str(source_dir / "model.safetensors"))
    for name, tensor in head.named_engine_tensors():
        if name not in state:
            raise KeyError(f"the head's {name} is not in {source_dir}/model.safetensors")
        state[name] = tensor.detach().to(state[name].dtype).cpu().contiguous()
    save_file(state, str(out_dir / "model.safetensors"))
    return out_dir


def _install_window() -> None:
    """``G2_DRAFT_WINDOW=W``: the online head trains on the last W positions of each row only (the completion and the
    context just before it). Its chain loss attends densely over the row, so a 16K-token row would need a 16K x 16K
    mask and scores; the held taps are also cut (and copied, so the full activations are not kept alive) before the
    step carries them. RoPE is relative, so the window's positions restarting at 0 change nothing inside it."""
    window = int(os.environ.get("G2_DRAFT_WINDOW", "0") or 0)
    if window <= 0:
        return
    from halo.models.draft import online_term

    original_flush = online_term.DraftForwardTerm._flush

    def _flush(self, target_logits):
        pending = self._pending
        if pending is not None and pending[0].size(1) > window:
            self._pending = tuple(t[:, -window:].contiguous() for t in pending)
        return original_flush(self, target_logits)

    online_term.DraftForwardTerm._flush = _flush


def _install() -> None:
    _install_window()
    steps = {int(s) for s in os.environ.get("G2_SNAP_STEPS", "").split(",") if s.strip()}
    if not steps:
        return
    from huggingface_hub import snapshot_download

    from halo.trainers.grpo.rollout import draft_sync

    source = Path(snapshot_download(os.environ["G2_HEAD"], revision=os.environ.get("G2_HEAD_REV") or None))
    out_root = Path(os.environ["G2_SNAP_DIR"])
    original_push = draft_sync.OnlineDraft.push

    def push(self, sender, step):
        original_push(self, sender, step)
        if step in steps and int(os.environ.get("RANK", "0")) == 0:
            target = save_head(self.head, source, out_root / f"head-{step}")
            print(f"[g2-snapshot] head at step {step} -> {target}", flush=True)

    draft_sync.OnlineDraft.push = push

    # The last step has no push after it, so its head is saved when training ends: the head the next push would send.
    original_callback = draft_sync.OnlineDraft.build_callback

    def build_callback(self, metrics):
        callback, draft = original_callback(self, metrics), self

        def on_train_end(args, state, control, **kwargs):
            if draft.overlap:
                draft.finish()
            if state.global_step in steps and int(os.environ.get("RANK", "0")) == 0:
                target = save_head(draft.head, source, out_root / f"head-{state.global_step}")
                print(f"[g2-snapshot] head at the last step {state.global_step} -> {target}", flush=True)

        callback.on_train_end = on_train_end
        return callback

    draft_sync.OnlineDraft.build_callback = build_callback


if __name__ == "__main__":
    _install()
    sys.argv = [TRAINER, *sys.argv[1:]]
    runpy.run_path(TRAINER, run_name="__main__")
