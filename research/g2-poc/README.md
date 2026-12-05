# G2 PoC: online EAGLE-3 draft during online GRPO, on the cheapest valid setup

Branch `g2-poc` (from `spec-core` 061a1f5d). The `drift` setting ran once on 2026-12-04. The numbers under
"Already measured" come from `~/fast/online_e2e.py` (same kit, 2026-12-02), which this driver extends. The overlap
code is CPU-tested only.

## Clean decode speed (2026-12-05, "go clean speed", 1x H100, 24.8 min, $2.14; `results/g2_poc_clean_speed_result_20261205-024350.json`, report `.report.json`)

This is a replay-only run (`--setting clean_speed`, `kit/clean_replay.py`) over the longdoc run's snapshots. It ran
nine server launches in turn on one H100.

**Method:**
- Each round first prefills its requests (`max_tokens 1`, prefix caching on), then sends them again in full.
- Speculative decoding with prefix caching was accepted on vLLM 0.32. Every timed pass hit the cache for
  99.3-100% of prompt tokens, so the automatic batch-1 fallback never triggered.
- Rounds fit the KV: 16 sequences at 4K and 16K, 8 at 32K.
- Decode is therefore timed with no prefill beside it. Figures are decode ms per token (request decode time over
  tokens); 95% bands over rounds; speedups paired by round.

| bucket | step | frozen accept | online accept | plain ms/tok | frozen ms/tok | online ms/tok | frozen vs plain | online vs plain | online vs frozen |
|---|---|---|---|---|---|---|---|---|---|
| 4K | 0 | 2.42 | = | 5.5 | 2.8 | = | 1.95 [1.86, 2.05] | = | 1 |
| 4K | 16 | 2.36 | 2.49 | - | 2.9 | 2.8 | - | - | 1.05 [0.99, 1.11] |
| 4K | 32 | 2.51 | 2.81 | - | 2.7 | 2.4 | - | - | 1.11 [1.07, 1.15] |
| 4K | 48 | 2.53 | 2.87 | 5.6 | 2.7 | 2.4 | 2.06 [1.94, 2.18] | 2.29 [2.06, 2.52] | 1.11 [1.07, 1.16] |
| 16K | 0 | 2.43 | = | 8.3 | 3.5 | = | 2.40 [2.08, 2.72] | = | 1 |
| 16K | 16 | 2.27 | 2.43 | - | 4.9 | 4.6 | - | - | 1.08 [1.04, 1.11] |
| 16K | 32 | 2.41 | 2.73 | - | 4.2 | 3.5 | - | - | 1.20 [1.03, 1.38] |
| 16K | 48 | 2.55 | 2.96 | 9.1 | 4.0 | 3.5 | 2.30 [2.04, 2.56] | 2.65 [2.51, 2.79] | 1.16 [1.07, 1.24] |
| 32K | 0 | 2.08 | = | 8.6 | 4.6 | = | 1.92 [1.46, 2.38] | = | 1 |
| 32K | 16 | 2.06 | 2.27 | - | 5.5 | 4.8 | - | - | 1.15 [1.09, 1.21] |
| 32K | 32 | 2.16 | 2.51 | - | 4.8 | 4.0 | - | - | 1.23 [1.11, 1.34] |
| 32K | 48 | 2.32 | 2.71 | 9.6 | 4.4 | 3.5 | 2.22 [1.95, 2.48] | 2.78 [2.45, 3.11] | 1.26 [1.13, 1.38] |

**Trends over policy step, online minus frozen:**
- acceptance: +0.0074 / +0.0088 / +0.0084 per step at 4K / 16K / 32K;
- ms per token: -0.0060 [-0.0081, -0.0038] / -0.012 [-0.019, -0.006] / -0.018 [-0.026, -0.009].
- Every band excludes 0.

**Verdict:**
- **Pure decode:** speculative decoding is 2-2.8x faster than no draft.
- **Online over frozen:** the online head beats the frozen public head by 11% at 4K, 16% at 16K and 26% at 32K at
  step 48.
- **The gap grows** with training steps and with context length. The public head is weakest at long context, and
  that is exactly where the online head gains most.
- **The longdoc run's ITL-based numbers were prefill-dominated:** about 36-96 ms per token there, against 5.5-9.6
  ms here.

## Long-document drift proof: result (2026-12-05, 49.9 min, ~$8.25)

Files: `results/g2_poc_longdoc_result_20261205-013644.json`, the corrected per-bucket reading
`results/g2_poc_longdoc_result_20261205-013644.report.json` (`kit/longdoc_report.py`), and training reward
components `results/longdoc_training_components.json`.

**Training (48 steps, ~30 s/step against the 18 s estimate):**
- Mean reward per 8 steps: 0.08, 0.01, 0.58, 0.60, 0.75, 0.67.
- From the logged completions, recomputed with the reward:
  - At step 1 the release already ends with the template.
  - By steps 6-12 it had dropped the brackets from the tag (`Evidence: P33 "..."`), so the template failed and
    reward was 0.
  - From step ~18 it settles on quoting the span in its reasoning ("The document states: "...""), then answering
    with the template. At step 24 the template holds in 94% of completions, the answer in 69%, the citation in 88%.
  - At step 48 the template holds in 100%, the answer in 56%, the citation in 75%.

**Repetition:**
- rep4 rose from ~0.05 to 0.22-0.34 (plain, frozen and online alike, so it belongs to the policy).
- The cause is the quote appearing twice, once in the reasoning and once on the evidence line: at step 48, 94% of
  completions repeat their quote.
- With the evidence quote removed, rep4 is 0.01-0.05.
- This is task-shaped copying, not degeneration.

**What `server_itl_ms` measures:** vLLM observes inter-token latency once per engine step per request
(`vllm/v1/metrics/stats.py`: one ITL sample per iteration, however many tokens it emitted). Under speculative
decoding it is therefore time per verify step, which emits 2-3 tokens, not time per token. The per-token figure is
`decode_ms_per_token`: request decode time (first to last token, own prefill excluded) over tokens.

**Contamination:**
- Each round sends 16 long prompts at once, and prefix caching is off.
- Requests start decoding while others are still prefilling. At 32K only ~11 sequences' KV fit, so 5 wait, and
  their prefills land in later steps.
- Every decode step that shares a prefill chunk is slow. Plain at 16K takes 36-51 ms per token against a
  KV-bandwidth estimate of ~16 ms for pure decode. At 32K it takes 83-96 ms against an estimate of ~20 ms.
- So long-context per-token numbers are mostly prefill. Speedups are understated, because pure long-context decode
  is KV-bandwidth bound and a 4-token verify reads the KV once.
- The two replay queues ran on separate GPUs and servers. Every paired comparison is within one GPU, but plain at
  step 0 (GPU 1) and step 48 (GPU 0) ran on different cards.

**Why online's per-step time is higher than frozen's:**
- The heads have the same architecture and config; the snapshot copies the release's config.json.
- Online needs fewer decode steps for the same tokens. A larger share of its steps therefore carry another
  request's prefill chunk, and its mean step time (the pooled ITL) rises.
- Per token, online is faster than frozen at every step except 32K step 16 (0.97 [0.88, 1.07]).

**Corrected per-bucket table:** acceptance length, and decode ms per token (own prefill excluded, others'
included). Speedups are paired by round.

| bucket | step | frozen accept | online accept | plain ms/tok | frozen ms/tok | online ms/tok | frozen vs plain | online vs plain | online vs frozen |
|---|---|---|---|---|---|---|---|---|---|
| 4K | 0 | 2.41 | = | 11.1 | 8.1 | = | 1.39 [1.20, 1.58] | = | 1 |
| 4K | 48 | 2.53 | 2.88 | 10.0 | 6.5 | 6.3 | 1.54 [1.36, 1.72] | 1.59 [1.40, 1.79] | 1.036 [1.007, 1.065] |
| 16K | 0 | 2.43 | = | 51.2 | 40.6 | = | 1.26 [1.15, 1.36] | = | 1 |
| 16K | 48 | 2.55 | 2.96 | 36.1 | 28.7 | 27.3 | 1.26 [1.19, 1.33] | 1.33 [1.27, 1.39] | 1.052 [0.987, 1.117] |
| 32K | 0 | 2.05 | = | 95.9 | 73.3 | = | 1.31 [1.11, 1.50] | = | 1 |
| 32K | 48 | 2.32 | 2.76 | 82.8 | 69.4 | 66.2 | 1.19 [1.06, 1.32] | 1.25 [1.11, 1.40] | 1.050 [1.006, 1.094] |

Online minus frozen acceptance, paired, at steps 16 / 32 / 48:
- 4K: +0.13 / +0.31 / +0.35
- 16K: +0.16 / +0.30 / +0.42
- 32K: +0.21 / +0.35 / +0.44

**Trends over policy step:**
- Online-minus-frozen acceptance: +0.0077 per step at 4K, +0.0087 at 16K, +0.0091 at 32K; every 95% band excludes
  0.
- Online-minus-frozen ms per token: -0.005 [-0.009, -0.001] at 4K, -0.030 [-0.051, -0.010] at 16K, -0.09
  [-0.20, +0.01] at 32K.
- Frozen acceptance did not decay: +0.003 to +0.006 per step. The policy's new style is partly easy to draft
  (quoted spans), so even the frozen head gained. Online gained 3-4x faster.
- At 32K the public head is weakest (2.05 at step 0 against 2.41 at 4K); online closes most of that by step 48
  (2.76).

**A clean decode-speed number needs a replay-only run (not run; needs Ben's go):**
- It reuses this run's checkpoints and heads on the volume.
- Prefix caching on. Each round first prefills its prompts (`max_tokens 1`), then decodes the same prompts, which
  hit the cache.
- Rounds sized to fit the KV: 16 sequences at 4K and 16K, 8 at 32K.
- One H100 runs all 9 launches in turn, so there is no cross-GPU variance: about 41 min, about $3.5; a 50-minute
  cap gives a worst case of about $4.3.
- Risk to check first: speculative decoding with prefix caching on vLLM 0.32's V2 runner. decode_bench assumes
  speculation needs prefix caching off. The probe cannot test this on CPU, so the job's first launch would show it.

## Long-document drift proof (prepared 2026-12-05, not run; `--setting longdoc`, launch `sh /tmp/g2l.sh`)

**Task: grounded QA over long documents with a verbatim citation.**
- The builder is `kit/longdoc_data.py` (deterministic, CPU, Qwen tokenizer).
- Each SQuAD v1.1 question's own paragraph is hidden among distractor paragraphs from other articles, numbered
  `[P1]..[Pn]` one per line, and grown to a bucket.
- Training uses SQuAD train at 4K / 8K / 16K tokens, interleaved: 88 rows per bucket.
- Replay uses held-out SQuAD validation at 4K / 16K / 32K: 16 documents each.
- The required ending is `Answer: <short answer>` followed by `Evidence: [Pk] "<span copied word for word>"`.

**Reward `citation`** (`halo/rewards/graders/citation.py`; `halo/rewards` is not a protected path):
- half for the answer: SQuAD-normalized exact match against any reference;
- half for the citation: the quote is verbatim in the paragraph it names, holds a reference answer, and is 8-400
  characters long;
- zero unless the template ends the completion.

Unit tests cover a fabricated or paraphrased quote, the right quote under the wrong or unknown tag, a quote without
the answer, padding after the evidence, the template not last, a missing or malformed template, an over-long quote,
and quotes that themselves hold quote marks. The local probe also grades real built rows: a perfect citation scores
1, a wrong tag 0.5, padding 0, a fabricated quote 0.5.

The guards from drift_clean are kept: `beta 0.04`, `mask_truncated_completions`, a 192-token completion budget.
lr is 5e-6.

**Feasibility:**
- **Context:** Qwen3-4B-Instruct-2507 has `max_position_embeddings` 262144, so 32K is native.
- **Public head:** config 40960 positions, rope_theta 1e6; trained by SpecForge on EagleChat, which is short chat,
  so 32K is far outside what it saw. Its replay acceptance by bucket at step 0 measures that.
- **Trainer memory** (one H100) for 16K rows at micro-batch 2:
  - about 45-48 GiB for the policy and its AdamW state (from the earlier runs);
  - plus about 8 GiB for the KL reference;
  - plus about 6 GiB of checkpointed activations;
  - plus about 2 GiB of recompute peak;
  - plus about 3 GiB for the online head;
  - about 64-67 GiB in total. Logits are computed for the completion rows only.
- **No 32K training rows:** 2 x 32K rows add about 6+ GiB more, leaving no margin, so 32K is replay-only.
- **Batch shape:** `per_device_train_batch_size 2` x `gradient_accumulation_steps 8` still gives 16 completions
  per step (4 prompts x 4).
- **Online head window:** it trains on each row's last 2048 positions (`G2_DRAFT_WINDOW`, a kit-side patch in
  `kit/snapshot_train.py`). Its chain loss attends densely, and a 16K row would need a 16K x 16K mask per chain
  step. The crop also keeps the held taps small.
- **Servers:** the training server runs at `--max-model-len 17408`, which holds KV for 16 rows of 17K, about
  40 GB. Replay servers run at 33792, where KV fits about 11 rows of 32K at once and vLLM queues the rest.
- **Decode metric at long context:** the round's wall time is dominated by prefill, so replay also records the
  server's own inter-token latency (`server_itl_ms`). That is the decode metric to read at 16K and 32K.

**Plan:**
- 48 steps, with snapshots at 16 / 32 / 48 plus step 0.
- Replay at every snapshot over all three buckets in the same server launch (4 rounds per bucket): frozen and
  online every time, no-draft at steps 0 and 48. That is 9 launches over the 2 GPUs.
- Expected about 48 min, about **$8.0**; the hard timeout of 60 min puts the worst case at **$9.92**.
- Step time is the big unknown (estimated about 18 s at a 9K-token mean). If it runs slower, the inner deadline
  skips the last replay launches rather than overrunning. Steps were sized to fit, not buckets or replay.
- The dataset is built in the job on the volume (`/cache/longdoc/v1`, sha printed) and reused by later runs.

## Drift proof, clean rerun (2026-12-04, "rerun clean", 32.0 min, $5.28; `results/g2_poc_drift_clean_result_20261204-214759.json`, chart data `results/drift_clean_chart.json`)

The drift_proof run, with the reward hack closed using Halo/TRL options only (no protected-path edit):

- `beta: 0.04`: a KL anchor to the release.
- `mask_truncated_completions: true`: clipped completions leave the loss.
- A `format` reward term `ends_with_answer` (weight 0.5): it pays only when the last line holds the `\boxed{}`
  answer, with at most 30 characters after it.
- 160-token budget, lr 3e-6, 200 steps, entry draft (overlap, push every 2), snapshots every 40 including 200.
- The live frozen arm ran after the replay (worst case still $9.92).

**Non-degenerate throughout.** The share of repeated word 4-grams per completion stayed near 0.01-0.02 everywhere:
in the trainer's logged completions (first 20 steps 0.018, last 20 0.016) and in every replay snapshot. The
completions printed at steps 1, 15 and 30 are normal step-by-step solutions.

| step | frozen accept | online accept | gap (paired) | frozen ms/step | online ms/step | gap tok/s (paired) | rep4 |
|---|---|---|---|---|---|---|---|
| 0 | 2.42 | (= frozen) | 0 | 2.90 | - | 0 | 0.013 |
| 40 | 2.43 | 2.61 | +0.18 [0.15, 0.22] | 2.81 | 2.69 | +270 [148, 391] | 0.012 |
| 80 | 2.43 | 2.68 | +0.25 [0.21, 0.28] | 2.85 | 2.76 | +179 [11, 347] | 0.015-0.018 |
| 120 | 2.46 | 2.73 | +0.27 [0.23, 0.31] | 2.84 | 2.66 | +389 [260, 518] | 0.015 |
| 160 | 2.54 | 2.82 | +0.29 [0.26, 0.31] | 2.75 | 2.49 | +578 [442, 715] | 0.010 |
| 200 | 2.47 | 2.82 | +0.35 [0.31, 0.40] | 2.80 | 2.52 | +616 [509, 722] | 0.016 |

The no-draft baseline is 4.78 ms/step at both step 0 and step 200.

**Trends over policy step** (96 rounds per series):
- online-minus-frozen gap: +0.0015 acceptance per step [+0.0013, +0.0017], -0.0013 ms per decode step
  [-0.0017, -0.0010], and +3.0 tok/s [+2.3, +3.7];
- frozen acceptance: +0.0004 per step [+0.0002, +0.0007];
- online acceptance: +0.0019 per step [+0.0016, +0.0023].

**Live arms (same steps, separate runs):**
- acceptance slope per policy version: online +0.0017 [+0.0014, +0.0021], frozen +0.0006 [+0.0003, +0.0008];
  the difference is +0.0012 [+0.0008, +0.0016];
- reward per 40 steps: online 0.24, 0.26, 0.32, 0.29, 0.18; frozen 0.35, 0.25, 0.40, 0.44, 0.40 (out of 1.5);
- clipped 72-89% throughout.

**Verdict:**
- **Clean.** There is no repetition or padding.
- **The online advantage grows steadily** with training: by step 200 it is +0.35 acceptance and 11% more tok/s
  than the frozen head on the same policy.
- **Frozen did not decay here.** The policy barely moved: reward stayed flat and most completions still clip. The
  160-token budget, with truncated completions masked out of the loss, left too little gradient (most samples are
  dropped) for the policy to learn to finish within budget. So this run shows the online head tracking and
  improving on a slowly moving policy, not rescuing a decaying frozen one.
- **Bigger drift without the hack** needs a budget the policy can meet sometimes but not always: for example 224
  tokens with the same guards, or the 192-token task with the guards and lr 5e-6. That is a new run.
- **Samples/s between the live arms is not comparable:** the online arm's measured window includes five 7.5 GiB
  checkpoint saves.

## Drift proof (2026-12-04, "go drift proof", 32.0 min, $5.29; `results/g2_poc_drift_proof_result_20261204-205736.json`, chart data `results/drift_proof_chart.json`)

**Setup:**
- **Training:** one 200-step online GRPO run with the entry's draft (threaded launch, push every 2). The task was
  GSM8K under a 192-token answer budget at lr 3e-6.
- **Snapshots:** policy and online head every 40 steps, including the last.
- **Replay:** at each snapshot, the frozen public head and that step's online head decoded the same 64 held-out
  GSM8K test prompts in 16 rollout-batch rounds (4x4, temperature 1, 192 tokens, fixed seeds). The no-draft
  baseline ran at steps 0 and 200.
- **Checks:** all pass; every draft session finished, `draft/ce` fell and `draft/top1` rose.

| step | frozen accept | online accept | gap (paired) | frozen ms/step | online ms/step | gap tok/s (paired) |
|---|---|---|---|---|---|---|
| 0 | 2.42 | (= frozen) | 0 | 2.93 | - | 0 |
| 40 | 2.40 | 2.85 | +0.45 [0.40, 0.50] | 2.77 | 2.39 | +591 [430, 751] |
| 80 | 2.32 | 2.52 | +0.20 [0.16, 0.24] | 2.92 | 2.72 | +355 [167, 543] |
| 120 | 2.23 | 2.56 | +0.33 [0.30, 0.36] | 3.14 | 2.81 | +597 [484, 710] |
| 160 | 2.08 | 2.49 | +0.42 [0.39, 0.44] | 3.38 | 2.87 | +856 [742, 970] |
| 200 | 2.24 | 3.29 | +1.06 [0.97, 1.15] | 3.18 | 2.42 | +1706 [1266, 2146] |

The no-draft baseline is 4.96 ms/step at step 0 and 4.90 at step 200.

**Trends over policy step** (least squares over all 96 rounds per series):
- frozen acceptance: -0.0014 per step [-0.0017, -0.0011];
- online acceptance: +0.0024 per step [+0.0016, +0.0032];
- online-minus-frozen gap: +0.0038 per step [+0.0032, +0.0045] in acceptance, -0.0031 ms per decode step
  [-0.0037, -0.0025], and +6.8 tok/s [+5.4, +8.2].

**Over this horizon the frozen head decays and the online head holds, so the gap widens.** By step 160 the online
head decodes 18% more tokens per second than the frozen one. At step 200 it decodes 34% more.

**Caveat: the policy found a reward hack.** The reward checks only the last `\boxed{}`, nothing penalises length
or a missing end-of-sequence token, and there is no KL term.

| steps | reward | mean length | clipped |
|---|---|---|---|
| 1-20 | 0.61 | 157 | 0.38 |
| 21-80 | 0.86-0.91 | 84-114 | under 0.1 |
| from ~81 | ~0.88 | 192 | 1.0 |

From about step 81 the policy writes the answer and then pads to the cap with "wait wait wait ...".
- **Steps 40 and 80 are clean.** The policy there was really learning to answer concisely, and online beat frozen
  by +0.45 and +0.20 acceptance.
- **Steps 120-200 measure a degenerate policy.** Repetition is easy to draft once a head adapts to it, so the
  online head's large step-200 gain mostly reflects that.
- **The direction holds either way:** frozen decays and online holds at every snapshot. A cleaner long run would
  add a length or end-of-sequence term, or a KL anchor.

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

- Under `rollout_draft_overlap: true` the loss forward only holds the taps. Their target logits are cut to the
  draft vocabulary as they are held (`DraftForwardTerm(deferred=True)`).
- `OnlineDraft.launch()` runs at the end of the weight sync (`_distributed_sync_weights`, after the policy and
  draft pushes), just before TRL's blocking rollout request. It queues the head's training on the held taps, and
  the gradient reduction, on the trainer's own stream, with no host sync. The GPU runs it while the trainer waits
  on vLLM.
- `finish()` runs as the rollouts return. It applies the update and frees the gradients before the loss forward.
  The served head is one policy step staler.
- `rollout_draft_push_every: N` pushes the head after every Nth policy push.
- The environmental (async) trainer refuses overlap.
- The chain loss runs over row chunks of 4096 tokens (`DraftForwardTerm(chunk_tokens=)`), backward per chunk, in
  both modes.

### The combo OOM (2026-12-04, `results/g2_poc_combo_result_20261204-144834.json`) and its fix

Every online arm died at step 19/20: "Tried to allocate 5.36 GiB; 62.45 GiB allocated, 10.79 GiB reserved but
unallocated". The old overlap path had three faults:

1. It ran the head's chain loss for the whole batch on a side CUDA stream. Memory a stream frees stays cached for
   that stream, so the loss forward could not reuse it. That is the 10.79 GiB.
2. It kept the update's gradients and their flat all-reduce copy alive through the next loss forward.
3. It launched before TRL's weight sync. The draft push then waited for the head work, which put it back on the
   critical path: sync was 0.47 s per step against frozen's 0.25 s.

The fix (sensitive files: `draft_sync.py`, `online.py`; `online_term.py` is not on the list):

- Use one stream.
- Run the chain loss in row chunks.
- Launch after the pushes, finish as the rollouts return.
- Skip the flat gradient copy on a single rank.

`memory_check.py` measures the real head (218.2M params, 2560 hidden, 32000 draft vocabulary) on CPU at the OOM
shape: rows of 1024 tokens, 512 of them completion, batch 16.

| | old path | new path |
|---|---|---|
| chain loss peak | 0.87 GiB per row; 14.6 GiB for the batch, cached for a side stream (GPU showed 10.79) | 5.4 GiB for 4-row chunks, in the pool the loss forward reuses |
| head memory live in the loss forward | 17.5 GiB | 1.3 GiB (held taps and draft-vocabulary logits) |

New CPU tests:

- Row chunks give the batch's loss sums, and its gradients to bf16 precision.
- Memory accounting: after the forward the term holds exactly one capture of the expected size, the launch
  releases it, and the finish frees the gradients.

In the combo run, overlap had already done its job: online's loss forward was 0.166 s per step, the same as
frozen's 0.164.

The analysis now reads runs that stopped early over the steps they logged and marks them PARTIAL. It also merges
result files by tag.

### What the combo showed (DAPO-Math, plain and frozen x3 complete, online x3 to step 18)

| | plain | frozen | online (partial) |
|---|---|---|---|
| rollout ms per decode step | 5.05 [4.98, 5.11] | 3.17 [3.08, 3.25] | 2.94 [2.81, 3.07] |
| samples/s/GPU | 2.155 [2.11, 2.20] | 2.937 [2.88, 2.99] | (needs complete runs) |
| acceptance slope per version | - | -0.0055 [-0.0107, -0.0003] | +0.0058 [-0.0014, +0.0130] |

The online-minus-frozen slope is +0.0113 [+0.0024, +0.0203], which excludes 0. Frozen's head decays as the
policy moves and online's does not.

Caveat: DAPO at 512 completion tokens is nearly degenerate for a 4B model. Reward is 0.02-0.05, 96-98% of
completions are clipped, and most groups carry no gradient. The drift came from the few groups that did. The
evidence is real, but a mid-difficulty task would be a cleaner drift source. GSM8K with a 256-token cap is the
cheap candidate: about half its completions would clip, so reward variance is high and generations are short. It
is not built until needed.

## Replay test (2026-12-04, "go replay", 10.8 min, $1.78; `results/g2_poc_replay_result_20261204-170129.json`)

This settles online-vs-frozen decode speed without the sampling noise of live RL. It ran in one 2xH100 container.

- **Training pass:** one online run, configured as gsm_stable's (GSM8K, 384-token cap, lr 5e-6, 30 steps). It saved
  policy checkpoints at steps 15 and 30. The trainer ran under `kit/snapshot_train.py`, which saves the online
  head pushed alongside each snapshotted policy.
- **Replay:** each policy snapshot was served on one H100 (`kit/replay.py`). The modes were no draft, the frozen
  public head, and the online head from the same step.
- **Prompts:** every mode decoded the same 64 GSM8K test prompts in 16 rounds of the rollout batch: 4 prompts x 4
  samples, temperature 1, the training system prompt, a 384-token cap and fixed per-sample seeds.
- **Bands:** 95% over the 16 rounds. Online minus frozen is paired by round.

| policy snapshot | mode | acceptance length | decode tok/s | ms per decode step | mean length |
|---|---|---|---|---|---|
| step 0 (release) | plain | - | 2573 [2395, 2752] | 4.66 [4.62, 4.69] | 273 |
| step 0 | frozen (= online at step 0) | 2.41 [2.36, 2.46] | 4636 [4320, 4953] | 2.57 [2.44, 2.69] | 271 |
| step 15 | frozen | 2.60 [2.54, 2.66] | 5050 [4655, 5445] | 2.41 [2.29, 2.54] | 269 |
| step 15 | online | 2.87 [2.78, 2.95] | 5549 [5137, 5961] | 2.20 [2.08, 2.32] | 270 |

**Online minus frozen at step 15, paired by round:**
- acceptance length +0.273 [+0.235, +0.311], or +10.5%;
- decode tok/s +499 [+361, +637], or +9.9%;
- ms per decode step -0.211 [-0.277, -0.145], or -8.8%.

The mean lengths are the same, so the online head decodes the same policy measurably faster. Frozen vs plain at
step 0 is 1.80x tok/s.

**Gaps and caveats:**
- **Step 30 is missing.** The last step has no push after it, so the wrapper saved no head for it. The
  checkpoint exists, but the replay needs both. The wrapper now also saves the head at train end (probe-checked,
  not GPU-run).
- **No plain baseline at step 15.** Plain ran only at steps 0 and 30, to keep the worst case under $5, so step 15
  has no plain row.
- **No decay at step 15.** The frozen head was not decaying here: its acceptance at step 15 was above step 0's.
  The online gain is adaptation to the moving policy on top of that.

## gsm_stable (2026-12-04, "go g2 stable", 26.9 min, $4.45; `results/g2_poc_gsm_stable_result_20261204-163121.json`)

GSM8K with completions capped at 384 tokens, policy lr 5e-6, 30 steps. One container ran plain, frozen and
online (overlap, push every step) three times each, rotated. All checks pass (`ALL=true`): every arm finished 30
steps, the parity probe passed, every draft session finished, `draft/ce` fell and `draft/top1` rose, and the
kit's logprob-gap check passed against 3 plain runs (online median 0.0060, allowed up to 0.0076; plain 0.0069 /
0.0062 / 0.0062).

| | plain x3 | frozen x3 | online x3 |
|---|---|---|---|
| samples/s/GPU | 3.69 [2.49, 4.89] | 4.22 [4.04, 4.39] | 4.40 [3.23, 5.56] |
| rollout ms per decode step | 4.56 [4.48, 4.63] | 2.83 [2.58, 3.09] | 2.88 [2.36, 3.40] |
| loss forward s/step | 0.116 | 0.120 | 0.111 |
| sync s/step | 0.178 | 0.187 | 0.228 |
| acceptance length, mean | - | 2.30 | 2.64 |
| acceptance slope per version | - | -0.0056 [-0.0090, -0.0022] | +0.0023 [-0.0034, +0.0080] |
| logprob gap | 0.0064 | 0.0077 | 0.0058 |
| reward (window mean) | 0.85 | 0.58 | 0.86 |
| clipped ratio | 0.16 | 0.80 | 0.33 |

- **Tracking:** frozen's acceptance decays as the policy moves, and online's holds. The online-minus-frozen slope
  difference is +0.0079 per version [+0.0013, +0.0146], which excludes 0, and online's mean acceptance is 15%
  higher.
- **Speed:** both draft arms decode about 1.6x faster than plain per decode step. Online's loss forward equals
  frozen's, so the overlap holds. Its only cost is the draft push, +0.041 s per step.
- **Not resolved:** online vs frozen on samples/s and decode-step rate; the bands overlap. Online did not lose
  speed for its higher acceptance on any measure that is resolved.
- **Reward sanity:** plain and online stay around 0.85. frozen-r1 collapsed to reward 0 from step 7 onward, with
  every completion clipped at 384 tokens. All three frozen arms drifted toward long, clipped outputs (clip 0.80),
  against 0.16 for plain and 0.33 for online.
  - Speculative decoding samples the target's distribution exactly, and the parity probe passed, so the draft
    itself does not cause this.
  - Each arm's trajectory diverges from sampling noise, and with 3 runs per arm this is chance as far as this run
    can tell.
  - The long, clipped outputs make frozen's samples/s and acceptance a harder case than online's. Read the rate
    rows with that in mind.

## gsm_combo (2026-12-04, Ben-approved, 22.8 min, $3.76; `results/g2_poc_gsm_combo_result_20261204-155402.json`)

GSM8K with completions capped at 256 tokens, lr 1e-5, 30 steps, one container. Arms in rotated order: plain x1,
frozen x3, online (overlap, with the OOM fix) x3. All 7 arms finished all 30 steps; there was no OOM.

| | plain (1) | frozen (3) | online (3) |
|---|---|---|---|
| loss forward s/step | 0.108 | 0.0945 | 0.0953 |
| sync s/step | 0.189 | 0.191 | 0.235 |
| acceptance length, mean | - | 2.37 | 2.71 |
| acceptance slope per version | - | -0.0001 [-0.0070, +0.0068] | +0.0209 [+0.0087, +0.0332] |
| samples/s/GPU | 4.37 | 5.67 [4.52, 6.82] | 5.35 [4.51, 6.20] |
| rollout ms per decode step | 4.61 | 2.91 [2.22, 3.59] | 3.12 [1.89, 4.36] |
| logprob gap | 0.0059 | 0.0095 | 0.0067 |
| reward (window mean) | 0.63 | 0.70 | 0.67 |

**Verdict:**
- Overlap took the head's training entirely off the critical path: online's loss forward equals frozen's. The
  only cost left is the draft push, +0.044 s per step. `push_every` can thin it.
- The online head tracks the moving policy. The online-minus-frozen slope difference is +0.021 per version
  [+0.007, +0.035], which excludes 0, and online's mean acceptance is 14% above frozen's.
- The parity probe passes and every draft session finishes. `draft/ce` falls and `draft/top1` rises.
- The kit's logprob-gap check fails: online 0.0067 [0.0029, 0.0105] against a single plain run at 0.0059. Frozen,
  which pushes nothing, is higher still at 0.0095. The gap follows each run's own trajectory, not the draft, and
  one plain run is too few for that check.

**Caveat: the trajectories are unstable at lr 1e-5 with a 256-token cap.** Some runs drifted into always-clipped
output, and their reward fell (online-r2 dropped to 0 for its last 8 steps; frozen-r3 dipped to 0.12). Sampling
alone makes the runs diverge, so rate bands are wide. The rate difference between online and frozen is not
resolved; both beat plain by about 1.5x per decode step. To resolve the rates, use a stabler setting: lr 5e-6, or
a 384-token cap. It needs no new code.

## Entry measurement (2026-12-04, 30.2 min, ~$4.99; `results/g2_poc_entry_result_20261204-175937.json`)

The submission's own command on both trees (`--setting entry`, `G2_BASE_TREE` = `git archive <base_commit>` with the
entry config copied in): plain = base + plain server, frozen = base + drafting server, online = this commit +
`HALO_ROLLOUT_DRAFT`. Samples/s/GPU medians: plain 3.142, frozen 4.465, online 4.020. Online tracks the policy
(slope difference +0.026 [+0.016, +0.036]) but loses ~0.12 s per step in its rollout phase and ~0.06 s in sync, so the
frozen head on the unchanged base is faster. Details in WRITEUP.md.

## Settings

- `ref`: GSM8K, lr 1e-6, 20 steps, 3 rotated rounds of plain / frozen / online_inline.
- `drift`: GSM8K, lr 1e-5, 30 steps, 1 round (above).
- `gsm_combo` (ran, above): GSM8K capped at 256 completion tokens, lr 1e-5, 30 steps. One container with plain x1,
  frozen x3 and online (overlap) x3, rotated.
- `combo_fill` (not run; superseded by gsm_combo): only the DAPO combo's missing evidence. Three online arms on the fixed path, plus one frozen arm as
  this container's speed control against the earlier job's frozen arms. Rounds 4-6, so `analyze.py <combo>
  <combo_fill>` merges them.
- `combo` (ran 2026-12-04): DAPO-Math-17k (reward well below 1, so most groups carry a gradient and the policy moves), lr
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
python g2_poc.py --setting combo_fill               # free: plan + cost
python g2_poc.py --probe-local                      # free: CPU checks in local Docker
modal run g2_poc.py::main --setting combo_fill --go # ~22 min, ~$3.7, hard cap 30 min = $4.96
python3 kit/analyze.py results/g2_poc_combo_result_20261204-144834.json g2_poc_combo_fill_result_*.json
```

Every run uses 2 GPUs and needs Ben's approval. The combo arms took 3.1-5.2 minutes each (the first two run cold).

## Pass criteria

- Every arm finishes all steps, the parity probe matches plain's, and the kit's `check_logprob_gap` passes.
- Every draft session finishes: `/start_draft_weight_update` count equals the policy push count, all 200.
- combo + combo_fill, merged:
  - All three online arms finish 20 steps.
  - The online-frozen slope difference still excludes 0.
  - Online's sync per step is within ~0.06 s of frozen's (the draft push only).
  - Online's loss forward equals frozen's.
  - Online's samples/s and rollout ms per decode step are no worse than frozen-r4's. That is the same-container
    control, and it is checked against frozen r1-r3 for host drift.

## Next

- Scale to gpt-oss-20b-online-grpo-ep2 (3x H100, 1 server + EP2 trainer, G1 public head 1.13x decode). Modal
  can run it as one 3-GPU container the same way, about $14.5/h. One round of 3 arms at 10 steps is ~30 min, ~$7.5.
  The G3 measurement, 3 rounds at 20 steps, is ~95 min, ~$23.
