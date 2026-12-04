# G2 PoC: online EAGLE-3 draft during online GRPO, on the cheapest valid setup

Branch `g2-poc` (from `spec-core` 061a1f5d). The `drift` setting ran once on 2026-12-04. The numbers under
"Already measured" come from `~/fast/online_e2e.py` (same kit, 2026-12-02), which this driver extends. The overlap
code is CPU-tested only.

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

## Drift run (2026-12-04, `--setting drift`, 11.5 min, ~$1.90; `results/g2_poc_drift_result_20261204-134529.json`)

GSM8K, policy lr 1e-5, 30 steps, one run per arm; the online arm trained the head inline. All checks passed.

| arm | samples/s/GPU | trained tok/s/GPU | step ms / generated token | mean length | loss fwd s/step | sync s/step | acceptance slope / version |
|---|---|---|---|---|---|---|---|
| plain | 3.24 | 556 | 0.90 | 172 | 0.125 | 0.186 | - |
| frozen | 4.19 | 1229 | 0.41 | 293 | 0.143 | 0.189 | -0.0055 [-0.013, +0.002] |
| online (inline) | 3.64 | 1002 | 0.50 | 275 | 0.286 | 0.241 | +0.0039 [-0.006, +0.014] |

- The arms' policies drifted apart in length (plain 172, frozen 293, online 275 tokens), so samples/s confounds
  speed with length. Per generated token, both draft arms beat plain by about 2x, but tokens normalization favours
  long rounds too. The clean rate is rollout ms per decode step (rollout phase / longest completion). The analysis
  now reads it from `completions/max_length`.
- Drift was mild (reward 0.88-0.92). Frozen's slope is negative and online's positive, but the online-frozen
  difference, +0.0094 per version [-0.003, +0.022], does not exclude 0.
- Online's step overhead is now placed: +0.143 s in the loss forward (head training) and +0.052 s in sync (the draft
  push). That is ~10% of a ~2 s step, which is why online trailed frozen despite ~+5% higher acceptance.

## Head training off the critical path (`rollout_draft_overlap`, `rollout_draft_push_every`)

- Under `rollout_draft_overlap: true` the loss forward only holds the taps. Their target logits are cut to the draft
  vocabulary as they are held (`DraftForwardTerm(deferred=True)`).
- `OnlineDraft.launch()` runs when the next rollouts are requested (`_generate_single_turn`). It trains the head on
  them and reduces its gradients on a side CUDA stream, with no host sync, while the trainer's GPU waits on the
  server. The next `on_step_end` applies the update with `finish()`, and a push applies any pending update first.
  The served head is one policy step staler.
- `rollout_draft_push_every: N` pushes the head after every Nth policy push.
- The environmental (async) trainer refuses overlap: its GPU is not idle during rollouts.
- CPU tests (`tests/cpu/models/test_online_draft.py`): one launch later, overlap gives the same update and metrics
  as inline. Push-every skips the right steps, and the keys need an online head. 120/120 draft and config tests
  pass, plus the docs and config convention tests.
- CPU bench (small Llama, 8x384 tokens). With no head, a training step's forward and backward took 0.77 s. Inline
  training raised it to 1.00 s (+0.23 s, +30%). Overlap measured 0.72 s, the same as no head within noise. The
  0.22 s of head work moves into `launch()`.
- On the H100 numbers above this should take ~0.14 s per step off online. With `push_every: 2` it also halves the
  0.05 s push. That should put online at or above frozen's step time with the higher acceptance.

## Settings

- `ref`: GSM8K, lr 1e-6, 20 steps, 3 rotated rounds of plain / frozen / online_inline.
- `drift`: GSM8K, lr 1e-5, 30 steps, 1 round (above).
- `combo` (next): DAPO-Math-17k (reward well below 1, so most groups carry a gradient and the policy moves), lr
  1e-5, 20 steps, 3 rotated rounds of plain / frozen / online (overlap). It gives drift and repeats in one job.
- Every `phase_time/*` and `completions/*` series is kept. `kit/analyze.py` reports per arm: samples/s, trained
  tokens/s, step ms per generated token, rollout ms per decode step, and acceptance slope over versions, each with a
  95% band. It also reports the online-frozen slope difference.
- Layout: the in-container side is `kit/container.py` (no Modal), so the local probe imports it at its container
  paths. The probe also checks the driver at `/root/g2_poc.py` with Modal stubbed, plus each setting's generated
  config and the first row of its dataset.

## Commands and cost (Modal 2x H100 + 12 cores + 96 GiB, $9.92/h by fastmodal's rates)

From this directory, with `~/fast/.venv`:

```bash
python g2_poc.py --setting combo                 # free: plan + cost
python g2_poc.py --probe-local                   # free: CPU checks in local Docker
modal run g2_poc.py::main --setting combo --go   # ~50 min, ~$8.3, hard cap 60 min = $9.92
```

Every run uses 2 GPUs and needs Ben's approval. If arms run slower than the estimate, the inner budget skips
the last arms rather than overrun the cap. The rotation means every arm still gets at least two rounds.

## Pass criteria

- Every arm finishes all steps, the parity probe matches plain's, and the kit's `check_logprob_gap` passes.
- Every draft session finishes: `/start_draft_weight_update` count equals the policy push count, all 200.
- combo: the online-frozen acceptance slope difference excludes 0. Online's rollout ms per decode step is no worse
  than frozen's, and online's step time is within frozen's band.

## Next

- Scale to gpt-oss-20b-online-grpo-ep2 (3x H100, 1 server + EP2 trainer, G1 public head 1.13x decode). Modal
  can run it as one 3-GPU container the same way, about $14.5/h. One round of 3 arms at 10 steps is ~30 min, ~$7.5.
  The G3 measurement, 3 rounds at 20 steps, is ~95 min, ~$23.
