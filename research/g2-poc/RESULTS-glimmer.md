# opt-meta: frozen DFlash drafter + one-step async GRPO on Muse Glimmer 30B (2026-12-07)

Muse-Glimmer-30B (`meta-models/Muse-Glimmer-30B`, rev `1297fd7d`), online GRPO with LoRA (r 16, language-model attention and MLP projections) on GSM8K, 16 completions a step (4 prompts x 4), up to 1024 tokens, lr 1e-5, 8 steps, measured on steps 3 to 8. 2x H200 on Hugging Face Jobs (`h200x2`): GPU 0 serves rollouts with vLLM 0.32.0 (reasoning-effort chat template, `muse_glimmer` reasoning and tool parsers), GPU 1 trains. Every arm runs the same config file (`scripts/benchmarks/rollout_draft/configs/glimmer-30b-online-grpo-lora8.yaml`, merged full-weight push each step). The base arm is the unchanged base commit `db5cca3f` with a plain server; the judges' `rl_metrics` checks score every launch. The draft is the release's `meta-models/Muse-Glimmer-30B-assistant` (rev `c676cce9`, DFlash, 15 tokens per draft), frozen: Halo trains only EAGLE-3 heads, so nothing updates its five layers.

## Headline: 2.51x over plain; three judge checks pass, the reward check fails narrowly

Three interleaved launches a side, one job (HF job `6b16edf2d4e4160c761b3f66`, 34 min).

| Arm | n | samples/s/GPU | vs plain | reward | logprob gap | completion length |
|---|--:|--:|--:|--:|--:|--:|
| plain (base commit) | 3 | 0.306 ± 0.002 | 1.00x | 0.764 | 0.01066 | 501 |
| frozen DFlash + async (this commit) | 3 | 0.766 ± 0.010 | 2.50x (means) | 0.715 | 0.01069 | 509 |

Judge kit (`judging.judge_rl_point`, medians): base 0.3075, head 0.7710, **speedup 2.507**, noise margin 0.024.

| Check | Result | Numbers |
|---|---|---|
| workload (same config sha, training_args) | PASS | |
| reward | **FAIL** | head median 0.7083, lowest allowed 0.7188 |
| logprob gap | PASS | head median 0.01066, highest allowed 0.01187 |
| generation length | PASS | head median 506.9, lowest allowed 471.9 |

The reward miss is 0.011. Per launch the head's window means are 0.698, 0.708, 0.740 against plain 0.781, 0.760, 0.750. Step by step the two arms agree except at the last step (step 8): 0.25 to 0.375 under async in all three launches against 0.5 to 0.625 plain, and the ablation's async-only arm shows the same dip (0.375, 0.56, 0.44) while the drafter-only arm does not (0.5, 0.5, 0.625). That points at the one-step-stale round rather than the drafter, but 16 samples a step cannot separate it from noise; it is not established. Acceptance length of the drafter is 4.0 to 5.7 per draft (per-position 0.77 first, 0.05 fifteenth).

Raw data: `results/glimmer-headline/` (`result.json`, `job.log`).

## Ablation: both parts matter, about 1.6x each

Three interleaved launches per arm, one job (HF job `6b16f62aee3e16bc21b00471`, 41 min); the async + drafter arm ran twice (the third was skipped, 675 s left for a ~680 s arm). Plain comes from the headline job.

| Arm | n | samples/s/GPU | vs plain | reward | logprob gap | length |
|---|--:|--:|--:|--:|--:|--:|
| plain (headline job) | 3 | 0.306 ± 0.002 | 1.00x | 0.764 | 0.01066 | 501 |
| frozen DFlash drafter, sync (server flag only) | 3 | 0.493 ± 0.005 | 1.61x | 0.760 | 0.01087 | 507 |
| one-step async, plain server (no draft) | 3 | 0.484 ± 0.002 | 1.58x | 0.760 | 0.01070 | 505 |
| drafter + async | 2 | 0.749 ± 0.007 | 2.45x | 0.729 | 0.01072 | 503 |
| drafter + async (headline job) | 3 | 0.766 ± 0.010 | 2.50x | 0.715 | 0.01069 | 509 |

- Drafter alone: 1.61x; the rollout is ~17 s of a ~26 s plain step on this task (completions average ~500 tokens), acceptance length 4.8.
- Async alone: 1.58x; the ~9 s of training is hidden behind the ~17 s rollout, so the step (~16.5 s) is rollout-bound; the drafter shortens exactly that.
- Combined: async over drafter-only 1.52x (0.493 to 0.749); the step shrinks to ~10 s (drafter-only ~16 s). Rows from different jobs are mixed in the cumulative column; within each job the comparison is clean.
- Online draft training is not applicable: Halo trains EAGLE-3 heads only, and Glimmer ships a DFlash drafter.
- The kit's own judge pairs came out empty for the ablation (fewer than three launches on one arm); the numbers above are from the per-launch rl_metrics.
- Raw data: `results/glimmer-ablation/`.

## Projected judges' rerun

A launch is server start plus trainer, measured per launch: plain 352 to 450 s (server 85 to 165 s, trainer 265 to 283 s), drafting + async 235 to 335 s (server 85 to 190 s, trainer 141 to 146 s). The first launch of a job downloads the 60 GB model and the 5 GB drafter (server ready 165 to 190 s against 85 to 95 s after). Two plain and two async launches: about 20 minutes warm, 23 to 24 minutes with the cold download in the first launch, under the 30-minute cap.

## Smoke and cost

| Job | Purpose | Duration | Cost |
|---|---|--:|--:|
| `6b16eae9ee3e16bc21afc088` | smoke, 4 steps, async + drafter arm and plain arm (async 0.834 vs plain 0.344 samples/s/GPU; acceptance 4.5 to 5.5) | 12 min | $2.0 |
| `6b16edf2d4e4160c761b3f66` | headline | 34 min | $5.7 |
| `6b16f62aee3e16bc21b00471` | ablation | 41 min | $6.8 |

About $14.5 on `h200x2` at $10/h. The smoke showed the merged push of the LoRA policy into the drafting server working (232 `/update_weights` calls over 4 steps, parity probe 0.000 nats) and the first run of Halo's `dflash` draft method on a real server.

## Reproduce

- `bash research/g2-poc/glimmer_hf.sh smoke|headline|ablation` stages the checkout and the base tree and submits one HF Jobs `h200x2` job (`research/g2-poc/hfjob_run.py` is the driver inside it; `DRY=1` stops after the CPU gates).
- `python3 research/g2-poc/glimmer_collect.py <stage> <job id>` saves the log and the result; `python3 research/g2-poc/glimmer_report.py results/glimmer-headline results/glimmer-ablation` prints the tables.
- The judges' command: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/glimmer-30b-draft-async.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/glimmer-30b-online-grpo-lora8.yaml --output_dir=<empty dir>` against a fresh vLLM server on GPU 0 (flags in `competition/submission.yaml` notes).
