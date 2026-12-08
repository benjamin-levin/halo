# opt-gpt-oss: online EAGLE-3 draft + one-step async GRPO on gpt-oss-20b (2026-12-07)

gpt-oss-20b (`unsloth/gpt-oss-20b-BF16`, rev `cc89b3e7`), online GRPO with LoRA (r 16, attention projections) on GSM8K, 16 completions a step (4 prompts x 4), up to 1024 tokens, lr 1e-5, 12 steps, measured on steps 3 to 12. 2x H200 on Hugging Face Jobs (`h200x2`): GPU 0 serves rollouts with vLLM 0.32.0, GPU 1 trains. Every arm runs the same config file (`scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-grpo-lora12.yaml`: flex_attention with live frozen sinks, harmony chat template pinned, merged full-weight push each step). The base arm is the unchanged base commit `db5cca3f` with a plain server; the judges' own `rl_metrics` checks score every launch. The head is the public `zhuyksir/EAGLE3-gpt-oss-20b-bf16` (rev `0f48def8`), served 3 tokens deep and trained online, pushed every 2nd step.

## Headline: 1.72x over plain, all four judge checks pass

Four interleaved launches a side, one job (HF job `6b16c3072d75eb8a069aef56`, 38 min).

| Arm | n | samples/s/GPU | vs plain | reward | logprob gap | completion length |
|---|--:|--:|--:|--:|--:|--:|
| plain (base commit) | 4 | 0.873 ± 0.035 | 1.00x | 0.881 | 0.01981 | 304 |
| online public head + async (this commit) | 4 | 1.516 ± 0.063 | 1.74x (means) | 0.895 | 0.01953 | 306 |

Judge kit (`judging.judge_rl_point`, medians): base 0.8845, head 1.5203, **speedup 1.719**, noise margin 0.101 (not within noise).

| Check | Result | Numbers |
|---|---|---|
| workload (same config sha, training_args) | PASS | |
| reward | PASS | head median 0.894, lowest allowed 0.838 |
| logprob gap | PASS | head median 0.01953, highest allowed 0.02195 |
| generation length | PASS | head median 306.1, lowest allowed 283.9 |

Raw data: `results/gptoss-headline/` (`result.json`, `job.log`).

## Ablation: the gain is the async overlap

Three interleaved launches a side, one job (HF job `6b16c7c8c52f69592717887b`, 38 min). Plain comes from the headline job.

| Arm | n | samples/s/GPU | step gain | cumulative vs plain | reward | logprob gap | length |
|---|--:|--:|--:|--:|--:|--:|--:|
| plain (headline job) | 4 | 0.873 ± 0.035 | | 1.00x | 0.881 | 0.01981 | 304 |
| frozen public head (the server flag only) | 3 | 0.984 ± 0.042 | +13% | 1.13x | 0.846 | 0.01987 | 314 |
| + online draft training (sync, no overlap) | 3 | 0.979 ± 0.078 | -0.5% | 1.12x | 0.873 | 0.02002 | 317 |
| + one-step async overlap | 3 | 1.659 ± 0.032 | +69% | 1.90x | 0.881 | 0.01923 | 301 |

- Judge kit, online sync vs frozen: speedup 1.000, noise margin 0.164, all four checks pass. Online async vs online sync: speedup 1.771, noise margin 0.077, all four checks pass.
- **The server flag** gives 1.13x, as the G1 decode bench measured (1.129x, acceptance 1.93). Acceptance length here is 2.03 to 2.04.
- **Online training of the public head** does not pay off on this run: acceptance length moves from 2.04 to 2.07 (2.08 to 2.10 under async), the training and push cost cancels it, and the sync arm is level with the frozen one (0.99x, inside noise). Twelve steps at lr 1e-5 do not move a LoRA policy far enough for the public head to decay.
- **Async overlap** is the whole gain. Rollout is ~4.4 s of a ~9 s plain step on this task (completions average 300 tokens); with the overlap the rollout is hidden behind training and the step is trainer-bound (~5 s).
- **Caveat:** the async arm ran 1.516 in the headline job and 1.659 in the ablation job (different nodes). The cumulative column mixes the two jobs; within each job the comparison is clean (headline 1.72x median; ablation async over sync 1.77x).
- Raw data: `results/gptoss-ablation/`.

## An earlier headline, before the shared prefetch fix

The first headline (HF job `6b16b820544e98e3afe7e6ee`, `results/gptoss-headline-prefix/`) ran before the coordinator's fix of `rollout_draft_prefetch`, which trained each step on the previous step's requested batch. It gave 1.628x (medians 0.8837 and 1.4391, noise margin 0.050) and the reward check failed narrowly (head median 0.8469 against a floor of 0.8488). Everything above is after the fix (`796d407a`); the prefix run is kept for the record only.

## Projected judges' rerun

The judges run the command twice on the base commit and twice on ours, within 30 minutes. A launch is server start (95 to 155 s) plus trainer (115 to 250 s), measured per launch: plain 254 to 393 s, async 192 to 314 s (the first launch of a job downloads the 42 GB model). Two plain and two async launches add up to about 19 to 22 minutes on H200, with the cold model download in the first launch.

## Smoke and cost

| Job | Purpose | Duration | Cost |
|---|---|--:|--:|
| `6b16b0446189de81a1f44d9f` | first smoke: staging copied 112 MB from the bucket mount for 17 min, no arm ran | 18 min | $3.0 |
| `6b16b4be544e98e3afe7d9b6` | smoke, 4 steps, async arm and plain arm | 10 min | $1.7 |
| `6b16b820544e98e3afe7e6ee` | headline before the prefetch fix | 37 min | $6.2 |
| `6b16c3072d75eb8a069aef56` | headline | 39 min | $6.4 |
| `6b16c7c8c52f69592717887b` | ablation | 38 min | $6.4 |

About $23.7 on `h200x2` at $10/h. The smoke showed the draft push route working on gpt-oss under Model Runner V2 (`/start_draft_weight_update` answered 200 twice in 4 steps; `draft/ce` fell from 8.61 to 7.72, `draft/top1` rose from 0.438 to 0.467).

## Reproduce

- `bash research/g2-poc/gptoss_hf.sh smoke|headline|ablation` stages the checkout and the base tree and submits one HF Jobs `h200x2` job (`research/g2-poc/hfjob_run.py` is the driver inside it; `DRY=1` stops after the CPU gates).
- `python3 research/g2-poc/hfjob_collect.py gptoss <stage> <job id>` saves the log and the result; `python3 research/g2-poc/hfjob_report.py results/gptoss-headline results/gptoss-ablation` prints the tables.
- The judges' command: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-draft-async.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-grpo-lora12.yaml --output_dir=<empty dir>` against a fresh vLLM server on GPU 0 (flags in `competition/submission.yaml` notes).
