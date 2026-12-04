"""Local (CPU) memory accounting of the online head at the 2026-12-04 combo OOM shape: Qwen3-4B's real EAGLE-3 head
(hidden 2560, draft vocabulary 32000, 3 taps), rows of 1024 tokens (512 prompt + 512 completion), 512 rows of logits.

It measures the peak memory one chain-loss forward + backward takes per row on CPU (RSS high-water mark), at the head's
real sizes, for 1 and 2 rows, and from that accounts for the trainer GPU at batch 16:

  old overlap path  the whole batch's chain loss on a side CUDA stream; what it frees stays cached for that stream,
                    out of the loss forward's reach, and the update's gradients and their flat copy live through the
                    next loss forward
  new overlap path  the same stream, row chunks of rollout_draft chunk_tokens (4096 = 4 rows), the update applied and
                    its gradients freed right after the rollouts return

    python3 memory_check.py          # in the Halo image, cwd = repo root (CPU only, ~2 GB RAM)
"""

from __future__ import annotations

import gc
import json

import torch

from halo.models.draft.eagle3_head import Eagle3DraftHead
from halo.models.draft.online_term import draft_chain_loss

HIDDEN, DRAFT_VOCAB, TARGET_VOCAB, LENGTH, COMPLETION, BATCH, CHUNK_TOKENS = 2560, 32000, 151936, 1024, 512, 16, 4096
CONFIG = {"hidden_size": HIDDEN, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
          "intermediate_size": 9728, "rms_norm_eps": 1e-6, "rope_theta": 5e6, "draft_vocab_size": DRAFT_VOCAB,
          "eagle_config": {"eagle_aux_hidden_state_layer_ids": [2, 18, 33]}}
GIB = 2**30


def _rss_hwm() -> int:
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("no VmHWM")


def _reset_hwm() -> None:
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def chain_peak(head: Eagle3DraftHead, rows: int) -> int:
    torch.manual_seed(0)
    taps = torch.randn(rows, LENGTH, 3 * HIDDEN, dtype=torch.bfloat16)
    embeddings = torch.randn(rows, LENGTH, HIDDEN, dtype=torch.bfloat16)
    ids = torch.randint(0, TARGET_VOCAB, (rows, LENGTH))
    valid = torch.ones(rows, LENGTH, dtype=torch.bool)
    target = torch.randn(rows, COMPLETION, DRAFT_VOCAB, dtype=torch.bfloat16)
    gc.collect()
    _reset_hwm()
    base = _rss_hwm()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _ = draft_chain_loss(head, taps, embeddings, ids, valid, steps=3, target_logits=target,
                                   target_in_draft_vocab=True)
    loss.backward()
    peak = _rss_hwm() - base
    head.zero_grad(set_to_none=True)
    del loss
    gc.collect()
    return peak


def main() -> None:
    torch.set_num_threads(4)
    head = Eagle3DraftHead(CONFIG, TARGET_VOCAB)
    params = sum(p.numel() for p in head.parameters())
    chain_peak(head, 1)  # warm-up: first-touch allocations
    one, two = chain_peak(head, 1), chain_peak(head, 2)
    per_row = two - one  # what each further row adds
    fixed = one - per_row  # gradients and the like
    capture = (LENGTH * 3 * HIDDEN * 2 + LENGTH * HIDDEN * 2 + LENGTH * 8 + LENGTH
               + COMPLETION * DRAFT_VOCAB * 4)  # bf16 taps + embeddings, ids, mask, fp32 draft-vocab logits
    grads = params * 4
    rows_per_chunk = CHUNK_TOKENS // LENGTH
    old_side_cache = fixed + per_row * BATCH  # the whole batch's peak, cached for the side stream
    old_through_forward = old_side_cache + 2 * grads + BATCH * capture  # + grads and flat copy + this step's capture
    new_peak_during_rollout = fixed + per_row * rows_per_chunk + BATCH * capture  # reusable by the loss forward
    new_through_forward = BATCH * capture  # the update is applied and freed before the loss forward
    report = {
        "head_params_M": round(params / 1e6, 1),
        "chain_peak_1_row_GiB": round(one / GIB, 3),
        "chain_peak_2_rows_GiB": round(two / GIB, 3),
        "per_row_GiB": round(per_row / GIB, 3),
        "capture_per_row_GiB": round(capture / GIB, 3),
        "old: side-stream cache the loss forward cannot reuse (GiB)": round(old_side_cache / GIB, 2),
        "old: head memory live in the loss forward (GiB)": round(old_through_forward / GIB, 2),
        "new: head peak during the rollout, same pool (GiB)": round(new_peak_during_rollout / GIB, 2),
        "new: head memory live in the loss forward (GiB)": round(new_through_forward / GIB, 2),
        "OOM report (combo online arms)": "62.45 GiB allocated + 10.79 GiB reserved-unallocated, 5.36 GiB asked",
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
