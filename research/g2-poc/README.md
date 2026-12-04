# G2 PoC: online EAGLE-3 draft during online GRPO, on the cheapest valid setup

Branch `g2-poc` (from `spec-core` 061a1f5d). Nothing on this branch has run on a GPU yet; the numbers under
"Already measured" come from `~/fast/online_e2e.py` (same kit, 2026-12-02), which this driver extends.

## Why this setup is the cheapest valid proof

- **Model: Qwen3-4B-Instruct-2507, dense.** It has a public EAGLE-3 head trained on the same checkpoint
  (`taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`), a Halo online-GRPO recipe, and the kit's qwen3-4b revision pin. A
  smaller Qwen (0.6B/1.7B) saves little: most of an arm's cost is fixed (server start ~135 s, trainer start ~40 s).
  It also has no head trained on that exact checkpoint, and a tiny model's decode is overhead-bound, so its speedup
  would not carry over. Qwen3.5 small models are hybrid linear attention: no `ngram`, and drafting needs state
  rollback. They are a worse first proof.
- **2 GPUs, not 1.** Halo's weight sync is NCCL only, and colocate mode is refused (`grpo_rules.require_vllm_server_mode`).
  NCCL refuses two ranks on one device, and a 4B full fine-tune (about 64 GB with AdamW) plus a vLLM server does
  not fit in 80 GB anyway. A 1-GPU version would need a new CUDA-IPC weight-sync transport. That is a sensitive-path
  change, and it would not measure the system the rows run.
- **H100 on Modal, not cheaper cards.** The Halo images are Hopper/Blackwell builds. The support matrix lists A100
  and 4090 as single-GPU LoRA only, not validated, so A10/L4/A100 would test a configuration no row uses.
  HF Jobs `rtx-pro-6000x2` costs $5.50/h at list price, against about $9.92/h for Modal 2x H100 with 12 cores and
  96 GiB. It is unvalidated for online RL (no FA4 on SM120), it rebuilds the vLLM venv in every job (+10 min) and
  it needs Ben's OK. `h200x2` costs $10/h, the same as Modal.
- **One container.** Halo's trainer image plus vLLM 0.32.0 in a venv with Halo's server patches. GPU 0 serves and
  GPU 1 trains (`torchrun --nproc_per_node=1 scripts/training/grpo/online.py`).

## Already measured (2026-12-02, 2x H100, 10 steps, policy lr 1e-6, k=3, one run per arm)

| run | arm | samples/s/GPU | accept. length | logprob gap | reward |
|---|---|---|---|---|---|
| draft lr 1e-4, one-step loss | plain / online / frozen | 2.31 / 3.30 / 4.20 | - / ~2.2 / ~2.45 | .00634 / .00608 / .00627 | .93 / .95 / .95 |
| draft lr 1e-5, TTT chain loss | plain / online / frozen | 2.89 / 3.79 / 4.24 | - / 2.36 -> ~2.66 / ~2.43 | .00649 / .00633 / .00666 | .93 / .94 / .94 |

What these runs showed:
- (i) The draft push works end to end: every draft session finished, the parity probe read 0.0 nats in every arm,
  and the logprob gap did not change.
- (iii) Drafting speeds up rollouts a lot on this model: frozen ran 1.47-1.82x plain.
- What they did not show: tracking. The policy hardly moves in 10 steps at lr 1e-6 with GSM8K reward ~0.93 (most
  groups have zero advantage), so the frozen head never decays. Online still beat it by ~+9.5% acceptance length
  through domain adaptation.
- Online was ~10% slower than frozen in samples/s despite the higher acceptance. The step wall was +0.24 s per step:
  +0.055 s of draft push and ~0.19 s of head training on the trainer's critical path.
- The plain arm always ran first, so cold-start order may inflate the speedup. Plain varied 2.31 vs 2.89 across
  containers.

## What this driver adds

- `--setting ref`: the recipe's lr 1e-6 and 20 steps (the reference row's length). It runs 3 rounds of plain,
  frozen and online, rotating the order so every arm runs first once. It gives samples/s with a 95% band, the kit's
  logprob-gap check over 3 vs 3 runs, and acceptance by policy version.
- `--setting drift`: policy lr 1e-5 (x10) and 30 steps, one round. The policy moves inside the run, so the
  frozen head's acceptance should fall while the online head's holds. This is the tracking proof (ii).
- Every `phase_time/*` series is kept, to place the online arm's overhead (build / generate / train / sync).

## Commands and cost (Modal 2x H100 + 12 cores + 96 GiB, $9.92/h by fastmodal's rates)

From this directory, with `~/fast/.venv`:

```bash
python g2_poc.py --setting ref           # free: plan + cost
python g2_poc.py --probe-local           # free: CPU checks in local Docker
modal run g2_poc.py::main --setting drift --go # ~20 min, ~$3.2, hard cap 30 min = $4.96
modal run g2_poc.py::main --setting ref --go   # ~44 min, ~$7.3, hard cap 60 min = $9.92
```

Both use 2 GPUs, so each needs Ben's approval. Run drift first: it is cheaper and answers the open question.

## Pass criteria

- Every arm finishes all steps, the parity probe matches plain's, and the kit's `check_logprob_gap` passes.
- Every draft session finishes: `/start_draft_weight_update` count equals the policy push count, all 200.
- drift: frozen acceptance, last 3 versions vs first 3, falls by more than 3%; online's does not fall.
- ref: frozen / plain and online / plain samples/s, with bands that do not overlap 1.0.

## Next (not on this branch yet)

- Take the head's training off the critical path. The trainer GPU sits idle while the server generates, so train
  the head on the held taps during the next rollout and push it at the next sync, one step stale. The draft push
  can also skip steps (`every N`). Either should close the online-vs-frozen gap the 12-02 runs showed.
- Scale to gpt-oss-20b-online-grpo-ep2 (3x H100, 1 server + EP2 trainer, G1 public head 1.13x decode). Modal
  can run it as one 3-GPU container the same way, about $14.5/h. One round of 3 arms at 10 steps is ~30 min, ~$7.5.
  The G3 measurement, 3 rounds at 20 steps, is ~95 min, ~$23.
