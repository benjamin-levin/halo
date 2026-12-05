# Online EAGLE-3 rollout draft for GRPO, trained off the critical path and pushed with the policy

DRAFT, not published. It goes on a Hugging Face Space at submission time. Track `opt-hf`, category `async-rl`,
model Qwen/Qwen3-4B-Instruct-2507. Team lead: @TODO-BEN-GITHUB-HANDLE

Status markers used below: **[measured]** = in `research/g2-poc/results/*.json`; **[prediction]** = not measured yet;
**[PENDING]** = a re-measure is running, numbers to be filled in.

## Summary

- **What.** Halo GRPO gets a speculative-decoding draft as part of the trainer. The trainer trains an EAGLE-3 head on
  the hidden states its own loss forward already computes, while it waits on rollouts, and pushes it into vLLM's drafter
  with every policy push over the same NCCL group. The draft follows the policy instead of decaying.
- **Honest baseline.** Drafting alone is not our contribution: a frozen public head served by vLLM with one flag, on
  the unchanged base commit, already runs **1.42x** the plain server (4.465 vs 3.142 samples/s/GPU) [measured]. We
  claim only what sits on top of that: (a) the head tracks the moving policy, (b) its training costs the critical path
  almost nothing, and (c) a better starting head from our data pipeline.
- **Result so far.** Online head vs plain server: 1.28x [measured, pre-fix commit]. Against the frozen head the
  pre-fix commit was *slower* (4.020 vs 4.465); the cause was found (head launch on the request path) and fixed; the
  re-measure is **[PENDING]** (section 4.1).

## 1. What we changed, where, why it is better

GRPO rollouts dominate the step: the trainer idles while vLLM decodes one token per target forward. An EAGLE-3 head cuts
target forwards per token and samples the target distribution exactly (parity probe reads 0.0 nats in every run), so
trained rows and log-probs keep their meaning. In RL the policy moves every step and a released head was trained on the
release, so its acceptance decays.

| # | Change | Where |
|---|---|---|
| 1 | Rollout draft as config (`rollout_draft_*`); startup preflight refuses a server that drafts otherwise; settings a drafting server cannot serve beside (`min_p`, a served adapter, R3 prefix cache) are refused at config time | `halo/configs/grpo.py`, `halo/trainers/grpo/rollout/engine_preflight.py` |
| 2 | Online EAGLE-3 head: replica on the trainer, trained with the test-time-training chain loss on the loss forward's detached hidden states; pushed into vLLM's drafter after each policy push (`/start_draft_weight_update`, vLLM 0.32.0 route) | `halo/models/draft/`, `halo/trainers/grpo/rollout/draft_sync.py`, `halo/weight_sync/` |
| 3 | Off the critical path (`rollout_draft_overlap`): the loss forward only holds the taps; head training runs on a worker thread / the trainer's own stream while the trainer waits on rollouts; `rollout_draft_push_every` thins the push (set to 2) | `draft_sync.py`, `online_term.py` |
| 4 | `HALO_ROLLOUT_DRAFT=<yaml>` merges `rollout_draft_*` keys from a file, so the same launch line runs on the base commit (which ignores it) | `halo/configs/parser.py` |
| 5 | Better head via a data pipeline (Qwen3-4B, section 3) | `scripts/draft_data/` (private branch `draft-data`; see TODO) |

Why better, in one line each: the head follows the policy (tracking, section 4.3); training it is hidden behind rollout
wait (section 4.2); and a head trained on the policy's own responses starts higher (section 3).

**Size.** At the entry HEAD the diff vs `base_commit` is 29 files, +1912/-7 lines under `halo/` and `scripts/`
(about 1.0k of it in `halo/`; the rest is the benchmark config, decode bench and prompts). **TODO: recompute at the
final commit.**

### Memory / OOM fix (brief)

The first overlap path died at step 19/20 on every online arm (`Tried to allocate 5.36 GiB; 62.45 GiB allocated, 10.79
GiB reserved but unallocated`). Three faults: the chain loss ran on a side CUDA stream, whose freed memory stays cached
for that stream (the 10.79 GiB); gradients plus their flat all-reduce copy lived through the next loss forward; and the
launch preceded TRL's weight sync so the draft push waited on head work. Fix: one stream, chain loss in 4096-token row
chunks with backward per chunk, launch after the pushes and finish as rollouts return, no flat copy on a single rank.
CPU measurement at the OOM shape: head memory live in the loss forward 17.5 GiB -> 1.3 GiB [measured, CPU,
`memory_check.py`]. After the fix all online arms finish (gsm_combo, gsm_stable, entry: every run completed all steps).

## 2. Method

- Head: EAGLE-3 (218.2M params, hidden 2560, 32000 draft vocabulary), initialised from the public
  `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`, fine-tuned online with the chain loss (adapted from SpecForge) on
  rollout-time hidden states; per-step update on the trainer, push into the server's drafter.
- Server: vLLM 0.32.0, `--speculative-config` eagle3, 3 speculative tokens, prefix caching off on every server (needed
  for speculation, so on all arms).
- Measurement: 2x H100 (1 trainer, 1 server), GSM8K, 16 completions a step (4 prompts x 4), cap 384 tokens,
  temperature 1, 20 steps (3 to 20 scored), medians of 3 launches per arm, fresh server per launch, rotated, one
  container; judged with the kit's `judging.judge_rl_point`. No kit row covers async RL for the HF track's models, so
  this is a benchmark of our own, run on both trees (`research/g2-poc/g2_poc.py --setting entry`).

## 3. A better starting head: data pipeline and training (Modal)

Reuse of our own Qwen3-4B pipeline (`scripts/draft_data/`, private branch `draft-data`): vLLM generates the policy's
responses (13.5k tok/s on 1 H100), hidden features are stored fp8 (at most 0.0015 accuracy loss vs bf16), giving
57M rows / 0.451 TiB at $0.16 per 1M rows; $13.6 data + $5.7 head training. Numbers from Ben's run notes, **TODO:
cite the exact result file/commit in the final version; they are not in this tree**.

| head | acceptance length (k=5, vLLM, greedy, 400 unseen prompts) | tok/s vs no draft |
|---|---|---|
| public `taobao-mnn/...-Eagle3` | 1.97 | - |
| ours, `full1` | 2.61 | 1.96x at concurrency 1; 1.60x at concurrency 64 (k=3) |

Scope: this head is **not** in the measured entry. The rerun downloads only public models, so the head must be on the
Hub first. **[PENDING / TODO Ben]**: publish it and re-run the entry with it as the start head, or leave it as a
separate measured-offline result. Any entry number with this head is a **[prediction]** until then.

## 4. Results

All numbers are on Qwen3-4B-Instruct-2507, GSM8K, 2x H100, from `research/g2-poc/results/`. Brackets are 95% bands over
launches (or over rounds in replay).

### 4.1 The entry command, pre-fix commit 99a389e7 (STALE; kept because it is the honest record) [measured]

`g2_poc_entry_result_20261204-175937.json`. All 9 launches finished 20 steps; parity probe 0.0 nats; every draft
session finished.

| | base, plain server | base, drafting server (frozen public head) | this commit (pre-fix), online head |
|---|---|---|---|
| samples/s/GPU, median [launches] | 3.142 [3.067, 3.144, 3.142] | 4.465 [4.410, 4.465, 4.486] | 4.020 [3.922, 4.020, 4.148] |
| rollout ms / decode step (mean) | 4.78 | 2.55 | 2.86 |
| rollout s / sync s per step | 1.68 / 0.24 | 0.92 / 0.24 | 1.04 / 0.30 |
| acceptance length, mean / slope per version | - | 2.50 / -0.0050 [-0.0118, +0.0019] | 2.73 / +0.0213 [+0.0142, +0.0285] |
| reward / logprob gap / length | 0.89 / 0.0060 / 249 | 0.86 / 0.0061 / 262 | 0.86 / 0.0062 / 266 |

- Online vs plain 1.28x (kit judge: speedup 1.280, noise margin 0.097); frozen vs plain **1.42x**.
- Online - frozen slope difference +0.026 [+0.016, +0.036] per policy version: the head tracks.
- But online was slower than frozen (4.020 vs 4.465): rollout phase +0.12 s, sync +0.06 s per step. Cause:
  `OnlineDraft.launch()` issued the head's chain loss and backward from the trainer's Python thread right before TRL
  sent the rollout request, so the request left late. **Fix (commit aa179a7a):** launch hands the captures to a worker
  thread, the request leaves at once, the update applies as rollouts return, and the head is pushed every 2nd policy
  push.
- The kit's reward check failed for both drafting arms vs 3 plain launches (head medians 0.858 / 0.861 vs floor
  0.865); we attribute this to sampling noise (~0.02 per launch at 288 completions) but the check did not pass, and we
  report it as failed.

### 4.1b The entry command, post-fix commit (`entry_fix`) **[PENDING]**

| | base, plain | base, frozen head | this commit, online head (worker thread, push every 2) |
|---|---|---|---|
| samples/s/GPU, median [launches] | TODO | TODO | TODO |
| rollout ms / decode step | TODO | TODO | TODO |
| rollout s / sync s per step | TODO | TODO | TODO |
| acceptance mean / slope | - | TODO | TODO |
| kit verdict (workload, reward, logprob_gap, generation_length) | - | TODO | TODO |

Final submission-grade row (the numbers that go in `submission.yaml` `result`): **[PENDING]** TODO. Claims to be
written once the row is in: online vs plain (TODO x), online vs frozen (TODO x, with CI; if not above 1.0 beyond noise
we say so and frame the contribution as tracking and quality, not speed).

### 4.2 Off the critical path [measured]

`gsm_stable`: online's loss forward equals frozen's (0.111 vs 0.120 s per step; plain 0.116). The remaining cost was
the draft push, +0.04 s per step, which `push_every` thins.

### 4.3 Tracking and speed in live RL: `gsm_stable` [measured]

GSM8K, cap 384, lr 5e-6, 30 steps, plain / frozen / online x3 each, rotated, one container (26.9 min, $4.45). All
checks pass: every run finished 30 steps, parity probe, every draft session finished, `draft/ce` fell and `draft/top1`
rose, kit logprob-gap check passes vs 3 plain launches.

| | plain | frozen head | online head |
|---|---|---|---|
| rollout ms / decode step | 4.56 [4.48, 4.63] | 2.83 [2.58, 3.09] | 2.88 [2.36, 3.40] |
| samples/s/GPU | 3.69 [2.49, 4.89] | 4.22 [4.04, 4.39] | 4.40 [3.23, 5.56] |
| acceptance length, mean | - | 2.30 | 2.64 |
| acceptance slope per version | - | -0.0056 [-0.0090, -0.0022] | +0.0023 [-0.0034, +0.0080] |
| logprob gap | 0.0064 | 0.0077 | 0.0058 |

- Frozen decays, online holds: online - frozen slope **+0.0079 [+0.0013, +0.0146]** per version.
- Rates (samples/s, ms per step) of online vs frozen are not resolved here: bands overlap, and the runs' policies
  drifted apart in length (148 to 373 tokens mean). Both draft arms decode about 1.6x faster than plain per decode
  step.
- Reward note: all three frozen runs drifted to long, clipped outputs (clip ratio 0.80; one collapsed to reward 0 from
  step 7) vs 0.16 plain, 0.33 online. Speculation samples the target exactly and the parity probe passed, so we read
  this as run-to-run divergence with n=3, not a draft effect, but we cannot prove it.

### 4.4 Same policy, decode only: replay [measured]

Same policy snapshot (step 15 of an online run), same 64 GSM8K test prompts, fixed per-sample seeds, 16 paired rounds:

| policy | mode | acceptance length | decode tok/s |
|---|---|---|---|
| step 0 | no draft | - | 2573 [2395, 2752] |
| step 0 | public head | 2.41 [2.36, 2.46] | 4636 [4320, 4953] |
| step 15 | frozen head | 2.60 [2.54, 2.66] | 5050 [4655, 5445] |
| step 15 | online head | 2.87 [2.78, 2.95] | 5549 [5137, 5961] |

Online vs frozen at step 15, paired: acceptance **+10.5% [+9.0, +11.9]**, decode tok/s **+9.9%** (+499
[+361, +637]), ms per decode step -8.8%. Frozen vs none at step 0: 1.80x. Caveats: step 30 missing (no head saved at
train end), no plain row at step 15, and the frozen head had not decayed by step 15, so the online gain is adaptation
on top of a still-good head.

### 4.5 Other settings [measured]

- `gsm_combo` (cap 256, lr 1e-5): slope difference +0.021 [+0.007, +0.035], acceptance +14% vs frozen; rates not
  resolved; unstable trajectories at that lr; kit logprob-gap check **failed** vs a single plain run (online 0.0067 vs
  0.0059; frozen 0.0095), which we read as trajectory noise with one reference run.
- DAPO-Math combo (online partial to step 18 after the OOM): slope difference +0.0113 [+0.0024, +0.0203]. Frozen ran
  2.94 vs plain 2.155 samples/s on that run's frozen/plain arms; online had no complete runs there.

## 5. Claims, scoped

- Measured: online head tracks the policy (three settings, intervals exclude 0 in each; the first two drift runs did
  not); online decodes the same policy ~10% faster than frozen in replay; head training is hidden behind rollout wait.
- Measured, against us: on the pre-fix commit, end-to-end samples/s is below the frozen-head base; reward check failed.
- Not claimed: any end-to-end win over the frozen head until 4.1b is in; any number for our own head inside the entry.
- Prediction: the better start head should add to both acceptance and tracking **[prediction, unmeasured together]**.

## 6. How to reproduce

Server (GPU 0, Halo vLLM 0.32.0 image), fresh per launch:

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --port 8000 \
  --dtype auto --weight-transfer-config '{"backend": "nccl"}' --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs --no-enable-prefix-caching --gpu-memory-utilization 0.85 --max-model-len 2048 \
  [drafting arms:] --speculative-config '{"method": "eagle3", "model": "taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3",
  "revision": "75313dfbc1b77b356c9315e6533d5b05a523dc34", "num_speculative_tokens": 3}'
```

Trainer (GPU 1, from the checkout root; the base checkout gets the config file copied in unchanged):

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml \
  torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo.yaml --output_dir=<empty dir>
```

Score each launch with the base checkout's `scripts/benchmarks/reference/rl_metrics.py grpo-online <dir> --config
<config> --gpus 2`; judge with `judging.judge_rl_point`. `research/g2-poc/g2_poc.py --setting entry` (or `entry_fix`)
runs the whole comparison in one Modal container. About 5 minutes per launch including server start.

## 7. Platforms used

| Platform | What ran | How much | Why |
|---|---|---|---|
| **Modal** (partner track) | Every PoC GPU run (drift, combo, gsm_combo, gsm_stable, replay), the entry measurement, Qwen3-4B EAGLE-3 data generation and head training | 2x H100 containers at about $9.92/h (12 CPU, 96 GiB): entry 30.2 min / ~$4.99, gsm_stable 26.9 min / $4.45, gsm_combo 22.8 min / $3.76, replay 10.8 min / $1.78, drift 11.5 min / ~$1.90; data $13.6 and head training $5.7. **TODO: total GPU-hours and $ incl. combo, entry_fix** | The only place with 2x H100 on demand with Halo's Hopper image; per-run containers and hard caps kept spend bounded |
| **Hugging Face Jobs** (not a listed partner track; not in `partner_tracks`) | Bonsai draft-head training on H200 | **TODO Ben: hours / $** | Separate head-training work; disclosed for completeness. **TODO: say how it relates to this entry (it is not part of the measured result)** |
| Hugging Face Hub | Pinned pulls of the model, public head and GSM8K | - | Public artefacts |

## 8. Third-party materials

- Models/data: Qwen3-4B-Instruct-2507 (Qwen team), GSM8K (OpenAI), `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` (our
  heads are fine-tuned from it).
- Methods/code: EAGLE-3 (Li et al., 2025) head and training-time-test chain loss; SpecForge (chain loss adapted);
  vLLM 0.32.0 speculative decoding and the drafter update route; TRL (rollout request path); the competition's kit
  (`rl_metrics.py`, `judging`).
- Coding agents: Claude Code (claude-opus-5-5; main and subagents, also Sonnet subagents), OpenAI agents "GPT-6 Astra"
  and "Sol 6.2".

## 9. Limits

- One model (Qwen3-4B dense), one task (GSM8K), one GPU type (H100), single trainer rank; vLLM only (SGLang has no
  draft update); TP/CP/PP trainers refused for the online head; the async (environmental) trainer trains inline.
- The draft push costs ~0.04 s per step; with a barely moving policy a frozen head is about as fast.
- Speculation needs prefix caching off, on both sides here.
- Rate differences between online and frozen are unresolved in live RL runs (policy trajectories diverge); the replay
  is the clean decode comparison.
- Kit reward check failed for both drafting arms in the pre-fix entry run; logprob-gap check failed in gsm_combo.

## 10. Builds on (proposed, TODO Ben to confirm)

EAGLE-3 (paper); `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`; SpecForge; vLLM 0.32 speculative decoding.

Team lead: @TODO-BEN-GITHUB-HANDLE
