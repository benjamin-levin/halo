# Online draft training and one-step async RL in Halo

White Circle Halo Competition. Tracks: opt-hf (Qwen3-4B-Instruct-2507), opt-mistral (Ministral-3-8B), opt-gpt-oss (gpt-oss-20b), opt-meta (Muse Glimmer 30B), opt-gemma (Gemma 4 26B-A4B), best-use tracks Modal and Lovable. Research track on dynamic speculation trees, which is not part of the entries.

## Summary

- GRPO spends most of each step generating rollouts. We train an EAGLE-3 draft head live beside the policy, so speculative decoding stays matched to the moving policy, and we overlap rollout and training by one step.
- One shared core and one roughly 120-line async change in Halo's online GRPO trainer, used unchanged on five model families (Qwen, Mistral, OpenAI, Meta, Google). A newer setting, `rollout_draft_async_ratio`, decides how many rounds run async; on `auto` it steers that share by measured drift (section 3).
- An organizer stated on Discord (Dec 6-7) that a LoRA row cannot be the main submission when the model has a full-finetune config. So every track except opt-hf and opt-meta now has a full fine-tune (all weights trained) as its main row. opt-hf was a full fine-tune from the start. opt-meta is still a LoRA row (see below). Our earlier LoRA results are kept in section 5, marked superseded.
- Main rows as each track's manifest states them. Speedups are kit medians over the unchanged base commit with a plain server, measured with the competition's own `rl_metrics` checks. All four checks pass on every main row. Minutes are the manifest's time for one launch (server start plus all steps):

| Track | Model | Training | GPUs (platform) | Speedup (medians) | Strictly on-policy | Minutes per launch |
|---|---|---|---|--:|--:|--:|
| opt-hf | Qwen3-4B-Instruct-2507 | full fine-tune | 2x H100 (Modal) | 2.609x | 1.70x (our head, online, sync); frozen public head 1.51x | 5 |
| opt-mistral | Ministral-3-8B | full fine-tune | 2x H200 (HF Jobs) | 2.049x (auto async ratio) | 1.406x (online draft, ratio 0) | 6 (plain about 5, ours about 4) |
| opt-gpt-oss | gpt-oss-20b | full fine-tune, official ep2 config | 3x H200 (Modal) | 1.683x | not measured on this row | 6 (4 to 6 measured) |
| opt-gemma | Gemma 4 26B-A4B | full fine-tune | 4x H200 (Modal) | 1.776x | not measured on this row | 6 (4 to 6 measured) |
| opt-meta | Muse Glimmer 30B | LoRA | 2x H200 (HF Jobs) | 1.971x | 1.39x (frozen DFlash drafter, sync) | 7 |

- opt-meta is a LoRA row. Muse Glimmer has full-finetune configs in Halo, so under the organizer's rule this main row is at risk. We ran four full-finetune attempts on 8x H200 (Dec 12 to 13). The fastest reached 1.64x, but none passed all four kit checks, so the main row stays LoRA (section 2, opt-meta).
- Honest baseline: a server flag alone (a frozen public or released drafter, which is not our work) gives 1.51x on opt-hf and 1.39x on opt-meta. On opt-mistral the strictly on-policy online draft gives 1.406x. On the gpt-oss and Gemma full-finetune rows we did not measure a drafter-only arm; on the earlier LoRA runs it was 1.13x and 1.41x (section 5). On opt-meta and opt-gemma the draft is the model's own released drafter, served frozen, so the async overlap is the part that is ours there.
- opt-meta first measured 2.51x, but that run failed the reward check narrowly; we reran at twice the samples and the final, all-checks-pass number is 1.97x (section 2).
- On Gemma, tuned MoE kernels, a calibrated draft depth and a pipelined weight push reached 1.938x, but that run failed the reward check, so the entry stays at 1.776x (section 4).
- The idea we want to put forward: when the draft head is trained inside the RL loop, a matched speculative-decoding draft model comes out of RL as a free byproduct.

## 1. What we built

### Shared core (spec-core)

- A family-agnostic draft configuration (`rollout_draft_*`), checked against the server at startup and switched on from one YAML file (`HALO_ROLLOUT_DRAFT`). The base commit ignores it and runs the same launch line.
- Online EAGLE-3 draft training (`halo/models/draft/`, `halo/trainers/grpo/rollout/draft_sync.py`). The head trains on the hidden states that the trainer's own loss forward already computes, with the chain loss adapted from SpecForge, and is pushed into vLLM's drafter through its draft-weight update route every few policy pushes (every 4th on Qwen3-4B, every 2nd on gpt-oss).
- Released drafters that Halo cannot train online (Muse Glimmer's DFlash, Gemma 4's MTP) are served frozen through the same config; nothing updates them, so there the only training-side change is the async overlap.
- Speculative decoding samples the target model's distribution exactly, so the draft only changes speed, not what is learned.

### One-step async overlap (`rollout_draft_prefetch`, `halo/trainers/grpo/online.py`)

- While the trainer trains on round t-1 and then updates the draft head, the server already generates round t with the weights of step t-1.
- Weights are pushed only at round boundaries, so each round is sampled whole by one policy version.
- Multi-rank (used by the gpt-oss and Gemma full-finetune rows): rank 0 talks to the server, the round is broadcast, and each FSDP rank keeps its own shard of the behaviour weights. With prefetch on, the allocator uses expandable segments.
- `rollout_draft_async_ratio` sets the share of round boundaries that are async. 1.0 is always async, 0 is strictly on-policy, `auto` is a controller (section 3).

### How async stays honest

| Property | How it holds | Measured (Qwen3-4B, 5 async launches, steps 3-12) |
|---|---|---|
| Each round is scored under the weights that sampled it | The trainer's old-policy pass swaps in the step t-1 weights for scoring only | Trainer-vs-engine logprob gap 0.00811 (async) against 0.00842 (plain) |
| One step of staleness is corrected | The PPO ratio exp(log pi_t - log pi_(t-1)) is genuinely clipped (checked against TRL 1.14.2) | Clip fraction 0.108% of loss tokens (largest single step 0.38%) |
| The lag is small | Learning rate 1e-6 | One-step drift 0.0081 nats per token, the same size as the engine gap |
| The overlap hides the rollout | Trainer waits for the prefetched round | Wait 0.74 s on average for a 5.10 s rollout, about 85% hidden |

The same check on the other main rows: gpt-oss one-step drift 0.017 to 0.018 nats per token per launch (at most 0.054 in a step), trainer wait 0.5 to 1.4 s a step; Gemma drift 0.007 nats per token, wait about 2.5 s a step; Glimmer drift 0.0074 nats per token (at most 0.0081), and the trainer never waits. On Ministral the auto controller measures the drift of every async round against its budget (section 3).

### The batch-shift bug

- The first version of the prefetch trained step t on the batch requested at step t-1 and rolled step 0's batch twice.
- It showed up in the judge kit's reward check. Steps 3 to 12 of the async arm saw different prompts from the plain arm's steps 3 to 12, so the rewards were not comparable.
  - On Ministral (LoRA) the first headline failed the reward check (0.119 against a floor of 0.125). On the batches async actually trained on, plain read 0.108 and async 0.106, so the draft was not at fault.
  - On gpt-oss (LoRA) the first headline failed narrowly (head median 0.8469 against a floor of 0.8488).
- Fix (commit "prefetch: train each step's own batch"): each step trains its own batch, in the sync order, each rolled once. After it the per-step rewards of the two arms line up (both read 0.56 on step 12 of the Ministral run). Every number in this writeup comes from runs on the fixed code. On the LoRA runs the speedups hardly changed: Qwen3-4B 2.59x before and 2.61x after, Ministral 2.32x before and 2.39x after (the cold step no longer rolls twice), gpt-oss 1.63x before and 1.72x after.

### Startup changes

- The trainer and the vLLM server start together, on different GPUs. The trainer polls the server's liveness route in its startup preflight (up to `--vllm_server_timeout=900`, 240 s by default) before its first request or NCCL group, so the server's compile and graph capture overlap the trainer's imports and model load, and no readiness wait is needed.
- A trimmed `--cudagraph-capture-sizes` list on the server, the same on both arms, which only shortens the server's start. On most tracks it is 1, 2, 4, 8, 16 to 64 in steps of 8, then 128, 256 and 512; on Glimmer it is 1, 2, 4, 8 and every multiple of 16 up to 512.
- A persistent compile cache in the harness, rooted by `G2_CACHE_ROOT` for job mounts.
- These change launch time, not what is measured. Measured launch walls (server start, trainer, scoring): Glimmer plain 510 s cold and 417 to 420 s warm, entry 353 s cold and 269 to 277 s warm; Gemma on the earlier LoRA runs, plain 400 s cold and 258 to 262 s warm, entry 242 s cold and 182 to 188 s warm.

## 2. Main rows per track

All main rows: online GRPO, a fresh vLLM 0.32.0 server per launch on GPU 0 beside the trainer on the other GPUs, arms interleaved, seed 42, scored with the base checkout's `rl_metrics.py grpo-online` and judged with the kit's `judging.judge_rl_point` (medians). The base arm is the unchanged base commit with a plain server and the same config file. Step counts, batch sizes and GPUs differ per track and are given in each section.

### opt-hf: Qwen3-4B-Instruct-2507 on DAPO-Math-17k

Full fine-tuning (`use_peft: false`), lr 1e-6, 16 completions a step (4 prompts x 4), up to 2048 tokens, 12 steps measured on steps 3 to 12, 2x H100 on Modal, 5 repeats per arm in the headline. This row was a full fine-tune from the start and has not changed.

| Arm | samples/s/GPU | reward | logprob gap | completion length |
|---|--:|--:|--:|--:|
| plain (base) | 0.584 ± 0.001 | 0.368 | 0.00842 | 1765 |
| online draft, own head, async | 1.522 ± 0.010 | 0.381 | 0.00811 | 1744 |

- Speedup 2.609x (medians 0.5833 to 1.5219), noise margin 1.4%.
- Judge checks: workload (same config sha and training_args) passes; reward 0.375 against a floor of 0.219; logprob gap 0.00811 against a ceiling of 0.00939; length 1747 against a floor of 1666.
- Reward noise: a launch scores 160 binary rewards, so one launch has a standard error of about 0.038 and the mean of five about 0.017. The +0.014 difference between head and plain is under one standard error.

Ablation (a second job, 4 interleaved repeats per arm, same config and window):

| Arm | samples/s/GPU | step gain | cumulative vs plain | reward | gap |
|---|--:|--:|--:|--:|--:|
| plain (headline job) | 0.584 ± 0.001 | | 1.00x | 0.368 | 0.00842 |
| frozen public head (server flag only) | 0.880 ± 0.004 | +51% | 1.51x | 0.416 | 0.00829 |
| + online draft training (public head) | 0.917 ± 0.004 | +4.2% | 1.57x | 0.394 | 0.00830 |
| + our own task-trained head (online, sync) | 0.994 ± 0.002 | +8.3% | 1.70x | 0.412 | 0.00819 |
| + one-step async overlap (headline job) | 1.522 ± 0.010 | +53% | 2.61x | 0.381 | 0.00811 |

- The server flag alone gives 1.51x. Everything above it is ours, and together it adds 1.73x on top of the flag (0.880 to 1.522).
- Online training and our own head each beat their neighbour by more than the 1.0% noise margin (kit pairwise: online public vs frozen public 1.039x, online own head sync vs online public 1.086x). Async is the largest single step: once speculation has shrunk the rollout, training is the bottleneck, and the overlap hides it.
- A 5-step smoke run of the async arm measured 1.44x over the same setup in sync mode.
- Caveat: plain and async rows come from the headline job, the three middle rows from the ablation job. Same config, hardware type and window, but not interleaved with each other.
- Tried and not used (one Modal job each, which Modal placed on 2x H200, 3 launches a side): vLLM's adaptive verification at k=5 was about 6.5% slower than fixed k=3 (1.653 against 1.767 samples/s/GPU in means, kit speedup 0.940); fixed k=4 was about 1.8% slower (1.723 against 1.755). k=3 stays.

### opt-mistral: Ministral-3-8B on DAPO-Math-17k (full fine-tune, auto async ratio)

`mistralai/Ministral-3-8B-Instruct-2512-BF16` (rev `fb3313d2`), full fine-tune, lr 1e-6, 16 completions a step (4 prompts x 4), up to 2048 tokens, 12 steps measured on steps 3 to 12, 2x H200 on Hugging Face Jobs, 3 interleaved launches a side. The draft is the one public EAGLE-3 head we found for this model, served 3 tokens deep and trained online. The entry sets `rollout_draft_async_ratio: auto`.

Main row, kit medians: 0.4307 to 0.8825, speedup 2.049x, noise margin 0.037. All four checks pass: workload; reward 0.206 against a floor of 0.1625; logprob gap 0.00549 against a ceiling of 0.00607; generation length 1940 against a floor of 1732.

Fixed ratios and auto, same config and platform, one HF Jobs job each (each job has its own plain arm):

| Async ratio | Base to head (kit medians) | Speedup | Noise margin | Reward (head / floor) | Logprob gap (head / ceiling) | Length (head / floor) | Checks |
|---|--:|--:|--:|--:|--:|--:|---|
| 0 (strictly on-policy online draft) | 0.4346 to 0.6112 | 1.406x | 0.010 | 0.206 / 0.200 | 0.00540 / 0.00605 | 1942 / 1722 | pass |
| 0.25 | 0.4298 to 0.6678 | 1.554x | 0.029 | 0.2125 / 0.200 | 0.00533 / 0.00604 | 1884 / 1633 | pass |
| 1.0 (always async) | 0.4349 to 1.0152 | 2.334x | 0.022 | 0.169 / 0.1875 | 0.00563 / 0.00612 | 1956 / 1793 | reward fails |
| **auto (the entry)** | **0.4307 to 0.8825** | **2.049x** | **0.037** | **0.206 / 0.1625** | **0.00549 / 0.00607** | **1940 / 1732** | **pass** |

- Always-async is the fastest but failed the reward check. Auto gives up some of that speed and passes every check.
- The three auto launches ran at 0.8825, 0.8854 and 0.7746 samples/s/GPU. Launch 3 is slower because its controller backed off after one high-drift round (section 3).
- The reward floor depends on the spread of each job's plain launches: 0.1625 in the auto job, 0.200 in the ratio-0.25 job. The head reward of 0.206 clears both.
- Acceptance length 2.53 to 2.55 at k=3.
- Core fixes this family needed: the multimodal wrapper hides the token ids from the text tower, so the capture arms on the composite model (+8 lines); the tower uses YaRN rotary scaling, which Halo's online head lacked, so the head builds a scaled table from transformers' initializer (+30 lines, matches `Ministral3RotaryEmbedding` to 1e-5); the public head ships in a non-vLLM format and a converter script renames it, values unchanged.

### opt-gpt-oss: gpt-oss-20b on GSM8K (full fine-tune, official ep2 config)

`unsloth/gpt-oss-20b-BF16` (rev `cc89b3e7`), the official `gpt-oss-20b-online-grpo-ep2` config unchanged: full fine-tune, EP2 over 2 trainer ranks, lr 1e-6, 8 completions a step, up to 1024 tokens, 20 steps measured on steps 3 to 20. Both sides add `--attn_implementation=flex_attention`, because the config's flash_attention_4 does not carry gpt-oss's attention sinks on Hopper. 3x H200 on Modal (server on GPU 0, trainer on GPUs 1 and 2), 3 interleaved launches a side. The draft is the public head `zhuyksir/EAGLE3-gpt-oss-20b-bf16`, served 3 tokens deep, trained online and pushed every 2nd policy push.

- Kit medians 0.3983 to 0.6704, speedup 1.683x. Means 0.386 to 0.690 (1.79x).
- All four checks pass: workload; reward 0.854 against a floor of 0.8125; logprob gap 0.0182 against a ceiling of 0.0211; generation length 390 (the base launches' lengths spread so widely that the kit's floor in this job is below zero).
- Launch-to-launch spread is large on this row: plain launches ran at 0.334 to 0.427 and ours at 0.607 to 0.793 samples/s/GPU, so the kit's noise margin is 0.51. The speedup is still outside it.
- Rollout ms per decode step 5.50 to 1.62 (3.39x, means). Trained tokens/s/GPU 1.68x.
- An 8-step allocator smoke (one launch an arm) measured a mean step of 9.1 s plain and 3.8 s async with expandable segments. A worst-shape warm-up and a CPU offload of the behaviour copy were tested and dropped (no gain; the offload cost 0.4 s a step).
- On GSM8K at lr 1e-6 most groups are all-correct, so only 2 to 8 of the 20 steps of a launch carry a nonzero gradient, on both sides. The reward check passes, but 20 steps is a short run.
- No drafter-only or on-policy arm was run on this row.

### opt-gemma: Gemma 4 26B-A4B on GSM8K (full fine-tune)

`google/gemma-4-26B-A4B-it` (rev `4d7ae498`), full fine-tune, lr 1e-6, EP1 + FSDP2 (ZeRO-3) over 3 trainer ranks, the parallelism of Halo's shipped `gemma4-26b-a4b-code-contests-full-ep1` recipe. 24 completions a step (6 prompts x 4), up to 1024 tokens, 12 steps measured on steps 3 to 12, 4x H200 on Modal (server on GPU 0, trainer on GPUs 1-3), 3 interleaved launches a side. The draft is Google's released MTP drafter `google/gemma-4-26B-A4B-it-assistant` (rev `6e5aaaf4`), served frozen 3 tokens deep.

- Kit medians 0.4765 to 0.8462, speedup 1.776x, noise margin 0.048. Means 0.476 to 0.843.
- All four checks pass: workload; reward 0.833 against a floor of 0.821; logprob gap 0.00754 against a ceiling of 0.00834; generation length 647 against a floor of 530.
- The reward check passes with a small margin. Plain launches scored 0.85 to 0.88 and ours 0.81 to 0.83 over 12 steps.
- Rollout ms per decode step 8.71 to 2.57 (3.38x, means). Trained tokens/s/GPU 2.02x.
- Smoke (6 steps, one launch an arm): peak reserved memory 101 GiB of 141 per trainer GPU, 0 allocator retries.
- The speculation itself is a server flag the base commit supports. Our part is the async overlap, its multi-rank version and the config-checked draft wiring. No drafter-only arm was run on this row.
- A faster Gemma setup exists but is not in the entry, because its run failed the reward check (section 4).

### opt-meta: Muse Glimmer 30B on GSM8K (LoRA, at risk)

This is still a LoRA row. Muse Glimmer has full-finetune configs in Halo, so under the organizer's rule a LoRA main row is at risk. We tried full fine-tuning; no attempt passed all four checks ("Full fine-tuning attempts" below).

`meta-models/Muse-Glimmer-30B` (rev `1297fd7d`), LoRA (r 16, language-model attention and MLP projections, merged full-weight push each step), lr 1e-5, up to 1024 tokens, 2x H200 on Hugging Face Jobs, vLLM 0.32.0 with the reasoning-effort chat template. The draft is the release's own DFlash drafter, `meta-models/Muse-Glimmer-30B-assistant`, served 15 tokens deep and frozen (acceptance length 4.0 to 5.7 per draft). Halo trains only EAGLE-3 heads, so nothing updates it.

Final run: 24 completions a step (6 prompts x 4), 10 steps, measured on steps 3 to 10 (192 samples), 3 interleaved launches a side, one job per pair.

| Pair (kit medians) | Base | Head | Speedup | Noise margin | Reward (head / floor) | Logprob gap (head / ceiling) | Length (head / floor) |
|---|--:|--:|--:|--:|--:|--:|--:|
| DFlash drafter + async vs plain (39 min job) | 0.3729 | 0.7349 | 1.97x | 0.040 | 0.755 / 0.677 pass | 0.01073 / 0.01212 pass | 506.5 / 467.1 pass |
| DFlash drafter alone, sync (strictly on-policy) vs plain (42 min job) | 0.3682 | 0.5110 | 1.39x | 0.040 | 0.771 / 0.677 pass | 0.01098 / 0.01181 pass | 505.1 / 454.8 pass |

- Workload passes in both pairs. Means in samples/s/GPU: plain 0.370 ± 0.005 and 0.371 ± 0.007, drafter + async 0.739 ± 0.008, drafter alone 0.513 ± 0.005.
- The async overlap adds 1.44x on top of the drafter alone (our part); the drafter alone is a server flag the base commit supports.
- Judges' rerun: plain 417 to 420 s warm, entry 269 to 277 s warm; base, base, head, head is about 26 minutes.

#### Full fine-tuning attempts (none passed)

Config `glimmer-30b-online-grpo-full10.yaml` and two variants of it: `use_peft: false`, lr 1e-6, FSDP2 with ZeRO-3 over 7 trainer ranks plus 1 vLLM server, 8x H200. Head arms use the released DFlash drafter, 15 tokens deep, as in the LoRA row. Every launch uses seed 42, which is part of the checked workload, so repeats redraw nearly the same samples: 3 launches a side measure timing noise, not reward noise. Attempts 3 and 4 are 1+1 screens: the kit's four checks on one launch a side (the pinned kit needs 3 a side for a verdict).

| Attempt | Workload | Launches | Speedup | Reward (head / floor) | Logprob gap (head / ceiling) | Length (head / floor) | Cost |
|---|---|---|--:|--:|--:|--:|--:|
| 1. Always-async head | GSM8K, 28 completions a step, 10 steps | 3 + 3, one HF job | 1.613x | 0.879 / 0.944 fail | 0.00804 / 0.00780 fail | 278 / 123 pass | about $16 |
| 2. Auto async ratio head (start 0.1) | same | 3 heads, scored against attempt 1's bases | 1.565x | 0.9375 / 0.9443 fail | 0.00696 / 0.00780 pass | 191 / 123 pass | about $7.3 |
| 3. Auto ratio head, workload B | DAPO-Math-17k, up to 2048 tokens, 28 a step, 10 steps | 1 + 1, Modal, one job per arm | 1.64x (1.43x in tokens/s) | 0.527 / 0.507 pass | 0.0104 / 0.0133 pass | 1224 / 1341 fail | about $15.9 |
| 4. Auto ratio head, workload A | GSM8K, 56 a step, 15 steps | head only; base skipped, rerun queued | not scored | 0.80 (head) | not scored | not scored | about $7.5 |

- Step-1 zero gradient. In attempts 1 and 2 every head launch logged a zero gradient at step 1, while base trained (grad norm 1.66). This is not a bug. With 4 completions a prompt, a step has zero gradient when every group is all right or all wrong, and all 152 zero-gradient steps across six result files fit that rule. Drafting changes which tokens are sampled at the same seed, so the head's first batch held no mixed group and the head stayed one update behind. Ministral's run with prefetch off shows the same pattern, so the async path is not the cause.
- Workload B. Both arms learn to stop hitting the 2048-token cap; the head learned it sooner (by steps 8 to 10, 0 to 14% of its answers clipped, against 14 to 54% for base). Its answers were 13% shorter, which raises samples/s. In tokens/s the gain is 1.43x. The length check exists to catch exactly this.
- Workload A. The job's time gate skipped the base launch (936 s left, 960 s needed). The head trained normally through step 6. After its first async round (step 7) its answers grew from 287 to about 1015 tokens, near the 1024 cap, and its reward fell to 0.45 to 0.54 in steps 12 to 14.
- Results: `research/g2-poc/results/glimmer-fullheadline`, `glimmer-fullauto`, `glimmer-fullB-split` and `glimmer-fullA` on the `opt-meta` branch. Attempts 1, 2 and 4 ran on Hugging Face Jobs (`h200x8`), attempt 3 on Modal.

#### The earlier 2.51x run and why we reran

| Run | Config | Speedup | Reward (head / floor) | Result |
|---|---|--:|--:|---|
| First | 16 completions a step, 8 steps, measured 3 to 8 | 2.51x | 0.708 / 0.719 | Reward check failed by 0.011; the other three checks passed |
| Rerun (final) | 24 completions a step, 10 steps, measured 3 to 10 | 1.97x | 0.755 / 0.677 | All four checks pass |

- The first run measured 6 steps x 16 samples. The kit's reward band is max(0.02, base spread), and launches share a seed, so at that sample count the band is narrower than sampling noise. Per launch the head's window means were 0.698, 0.708 and 0.740 against plain 0.781, 0.760 and 0.750.
- Step by step the arms agreed except at the last step, where async read 0.25 to 0.375 against 0.5 to 0.625 plain; the async-only arm showed the same dip and the drafter-only arm did not. That points at the one-step-stale round, but 16 samples a step cannot separate it from noise and we did not establish it. At twice the samples the reward is inside the band (window means 0.753 plain and 0.767 async).
- The speedup fell from 2.51x to 1.97x because plain gains more from the bigger batch (its rollout batches better), not because the entry slowed down.

Ablation (first config, 16 completions x 8 steps, 3 interleaved launches per arm, one job; the async + drafter arm ran twice because of the time cap):

| Arm | n | samples/s/GPU | vs plain | reward | logprob gap |
|---|--:|--:|--:|--:|--:|
| plain (headline job) | 3 | 0.306 ± 0.002 | 1.00x | 0.764 | 0.01066 |
| frozen DFlash drafter, sync (server flag only) | 3 | 0.493 ± 0.005 | 1.61x | 0.760 | 0.01087 |
| one-step async, plain server (no draft) | 3 | 0.484 ± 0.002 | 1.58x | 0.760 | 0.01070 |
| drafter + async | 2 | 0.749 ± 0.007 | 2.45x | 0.729 | 0.01072 |
| drafter + async (headline job) | 3 | 0.766 ± 0.010 | 2.50x | 0.715 | 0.01069 |

- On this task a plain step is about 26 s, of which the rollout is about 17 s and training about 9 s. Each part alone gives about 1.6x: the drafter shortens the rollout, and async hides the training behind it. Together the step is about 10 s (async over drafter-only 1.52x here).
- This ablation is from the first config and a different job from the final pairs, so its ratios (drafter alone 1.61x) differ from the final ones (1.39x).
- Smoke: the merged push of the LoRA policy into a drafting server worked (232 weight updates over 4 steps, parity probe 0.000 nats), and it was the first run of Halo's `dflash` draft method on a real server.

### Also ported, not measured on GPU: environmental trainer

The same overlap (`rollout_draft_prefetch`, default off) is ported to Halo's environmental GRPO trainer, on branch `env-async`. Its existing `enable_prefetch` had the same batch-shift bug class: a step trained the prompts the loader gave the previous step, a cold step rolled batch 0 twice and the last batch was rolled and never trained. The port keeps each step on its own batch, scores each round under the adapter version that sampled it, and clips the PPO ratio. CPU tests cover it. Two things are untested because they need GPUs: the scoring swap under FSDP2 and expert-parallel shards, and an end-to-end step on Inkling 2. We have no speedup number for it.

## 3. Auto async ratio

Code: `halo/trainers/grpo/rollout/async_ratio.py` (the controller) and `halo/trainers/grpo/online.py` (the schedule and wiring). Tests: `tests/cpu/grpo/test_online_prefetch_auto_ratio.py`.

Always-async on the Ministral full fine-tune was the fastest setting and failed the reward check. Strictly on-policy passed and was much slower. We did not want to hand-pick a value in between for each model, so the share of async rounds became a setting with an automatic mode.

### Fixed ratio

- `rollout_draft_async_ratio` takes a share in [0, 1] of the round boundaries at which the next round is requested early (one step stale). 1.0 is always async (the old behaviour), 0 is strictly on-policy.
- Async rounds are spread evenly with a Bresenham-style schedule: boundary b is async when floor((b+1)r) > floor(br). For example 0.4 gives async on 2 of every 5 boundaries.
- The schedule uses exact rational arithmetic and no random numbers, so every rank reads the same schedule from the same round count.
- On-policy rounds skip the behaviour-weight swap, so their drift is exactly 0.

### `auto`: a closed-loop controller

- Signal: after each async round, that round's drift d, logged as `prefetch/drift_mean` (mean |log pi_now - log pi_sampling| over loss tokens).
- Budget: 2.0x a running mean g of the trainer-vs-engine logprob gap that TRL logs as `sampling/sampling_logp_difference/mean` (an EMA with weight 0.1). So the budget scales with each model's own numerics instead of being a fixed number of nats.
- Update after an async round: error e = clip((B*g - d) / (B*g), -1, 1) with B = 2.0, then r <- clip(r + 0.25*e, 0.1, 1).
- After an on-policy round (no drift measured) r rises by 0.025, so a run held low climbs back once drift falls.
- The ratio starts at 0.5. A fractional accumulator adds r at each boundary and makes the next round async when it reaches 1.
- Reward is not used as a signal. Per-step reward on a small group is too noisy to steer by.
- Ranks agree: each rank's measurements are gathered with `all_gather` and summed in rank order, so every rank takes the same decision.
- It requires `vllm_importance_sampling_correction`, because TRL logs the gap only with that correction on. The trainer raises at startup otherwise.
- It logs `prefetch/async_ratio` at each round boundary, and `prefetch/drift_budget` once a gap has been measured.
- The four constants (budget 2.0x, start 0.5, floor 0.1, step 0.25) were set once from first principles. They were not tuned on the task.

### What it did on Ministral

| Setting | Speedup | Checks |
|---|--:|---|
| always async (1.0) | 2.334x | reward fails (0.169 against 0.1875) |
| fixed 0.25 | 1.554x | pass |
| auto | 2.049x | pass |

Per-launch trace of the auto runs:

- Launches 1 and 2: the ratio climbed from 0.5 to 1.0 over the 12 steps.
- Launch 3: one async round drifted 0.0205 nats against a budget of 0.0098. The ratio fell to 0.32 and recovered to about 0.54 by the last step. That launch ran at 0.775 samples/s/GPU against about 0.88 for the other two.

So the controller did what it was built to do: it ran mostly async while drift stayed inside the budget and backed off when one round moved too far. The cost is run-to-run variance in speed. One job of 3 launches is all the evidence we have; we have not tested it on other models or longer runs.

## 4. Gemma: draft depth by batch size, tuned MoE kernels, pipelined weight push (not in the entry)

We tried three server- and sync-side changes on the Gemma full fine-tune. Together they were faster, but the run failed the reward check, so none of this is in the entry.

### Tuned MoE kernels

- vLLM ships no fused-MoE tile config for Gemma 4 26B-A4B's expert shape (E=128, N=704) on H200, so it falls back to a default.
- We autotuned one (`scripts/benchmarks/rollout_draft/tune_moe.py`, 1x H200 on Modal). Against the default, the tuned kernels ran 0.995x to 1.08x per batch size. The gain is small.

### Draft depth by batch size

- A calibration script (`scripts/benchmarks/rollout_draft/calibrate_draft_depth.py`, now in `core`) measured the MTP drafter's per-position acceptance on GSM8K prompts and the cost of a verify step for each batch bucket from 1 to 32.
- Conditional acceptance was about 0.9 at every position (0.88 to 0.92 for positions 1 to 6).
- It picked depth 5 for every batch size from 1 to 32 (`num_speculative_tokens_per_batch_size: [[1, 32, 5]]`), in place of the hand-picked k=3.
- We did not use vLLM 0.32's own adaptive verification. On opt-hf it lost 6.5% (section 2): it drafts the maximum depth and trims only the verify.

### Pipelined weight push

- The policy push to vLLM now sends chunks of 4 GiB with one chunk in flight, and makes no extra copy of tensors the push itself built.
- On Gemma it cut the per-step weight sync from about 1.51 s to about 1.02 s.
- This change is on the `gemma-tune` branch, not in `core`.

### Result: faster, but the reward check failed

All three together, 4x H200 full fine-tune, 3 plain and 3 head launches, one Modal job:

| | Base (plain) | Head | Speedup | Noise margin | Reward (head / floor) | Logprob gap (head / ceiling) | Length (head / floor) |
|---|--:|--:|--:|--:|--:|--:|--:|
| Depth 5 + tuned kernels + pipelined push, always async | 0.4911 | 0.9515 | 1.938x | 0.085 | 0.825 / 0.834 fail | 0.00774 / 0.00826 pass | 624 / 499 pass |

- The head's median reward was 0.825 against a lowest allowed 0.834. In this job the plain launches' rewards were tight (0.854 to 0.863), which raised the floor.
- Logprob gap and length passed. Workload passed.
- So the entry stays at 1.776x. A rerun with the auto async ratio on the head arm ran on Dec 12 (Modal, 4x H200, $10.26). Its two completed head launches ran 0.793 and 0.865 samples/s/GPU against plain 0.439 to 0.467, about 1.82x. The job's time gate skipped the third head launch (261 s left, 504 s needed), so the pinned kit (3 launches a side) gives no verdict, and we do not count it. Result: `research/g2-poc/g2_poc_gemma_fullratio_result_20261212-180159.json` on the `gemma-tune` branch.
- Result file: `research/g2-poc/g2_poc_gemma_fullauto_result_20261212-130801.json` on the `gemma-tune` branch. In that file "auto" names the depth-by-batch-size setting; the head arm there is always async.

## 5. Earlier LoRA runs (superseded)

These were the main rows of opt-mistral, opt-gpt-oss and opt-gemma until the organizer's statement on LoRA rows. They are no longer submitted. We keep them because the ablations are still the best evidence we have for which part does what on these models. Same harness and kit as section 2: 16 completions a step (4 prompts x 4), 12 steps, measured on steps 3 to 12, a fresh vLLM 0.32.0 server per launch on GPU 0 beside the trainer on the second GPU, arms interleaved. Table values are means with one sd over launches; quoted speedups from the judge kit use medians.

| Track | Model | GPU | Speedup (medians) | Drafter alone / strictly on-policy | Judges' rerun (min) |
|---|---|---|--:|--:|--:|
| opt-mistral | Ministral-3-8B, LoRA | 2x H100 (Modal) | 2.39x | 1.41x (frozen head and online sync, same rate) | about 23 |
| opt-gpt-oss | gpt-oss-20b, LoRA | 2x H200 (HF Jobs) | 1.72x | 1.12x (online sync); frozen public head 1.13x | 19 to 22 |
| opt-gemma | Gemma 4 26B-A4B, LoRA | 2x H200 (HF Jobs) | 2.02x | 1.41x (frozen MTP drafter, sync) | about 18 |

### opt-mistral, LoRA: Ministral-3-8B on DAPO-Math-17k

LoRA (r 32 on the language model's seven projections, lr 1e-5), up to 2048 tokens, 2x H100 on Modal, 3 repeats per arm. The draft is the one public EAGLE-3 head we found for this model, served and trained online.

| Arm | samples/s/GPU | step s | reward | logprob gap | length | acceptance |
|---|--:|--:|--:|--:|--:|--:|
| plain (base) | 0.3576 ± 0.0006 | 22.4 | 0.173 | 0.00566 | 1964 | |
| online draft + async | 0.8567 ± 0.0071 | 9.3 | 0.160 | 0.00551 | 1981 | 2.43 |

Judge kit (medians): speedup 2.387 (0.3575 to 0.8534), noise margin 0.010; reward 0.156 against a floor of 0.149; logprob gap 0.00551 against a ceiling of 0.00632; length 1986 against a floor of 1860; workload passes.

| Arm | samples/s/GPU | step gain | cumulative vs plain | acceptance | reward | gap |
|---|--:|--:|--:|--:|--:|--:|
| plain (headline job) | 0.3576 ± 0.0006 | | 1.00x | | 0.173 | 0.00566 |
| frozen public head (server flag) | 0.5036 ± 0.0007 | +41% | 1.41x | 2.40 | 0.185 | 0.00557 |
| + online draft training, sync | 0.5060 ± 0.0016 | +0.5% (inside the 1.1% margin) | 1.41x | 2.43 | 0.169 | 0.00560 |
| + one-step async | 0.8567 ± 0.0071 | +69% | 2.40x | 2.43 | 0.160 | 0.00551 |

- Async is the step that is ours here: it adds 1.69x on top of the online sync arm. With the rollout cut to about 9 s, LoRA training (about 8 s) is half the step, and async hides it.
- Online training adds nothing measurable on this run. In 12 LoRA steps at lr 1e-5 the policy barely leaves the release the public head was trained on. It costs nothing either.
- One-step drift 0.0053 nats beside a 0.0055-nat engine gap, and a trainer wait of 0.9 s per step.
- Caveat: plain and async come from the rerun headline job, frozen and online sync from the ablation job. Plain ran 3.7% faster in the rerun than in the first headline job (0.3576 against 0.3448), so cross-job links carry about that much spread. (The kit's median judge gives 2.387x, the cumulative column 2.40x from means.)
- Why LoRA then: full fine-tuning of 8.5B parameters with AdamW needs over 130 GB on the one trainer GPU, which an 80 GB H100 does not have. The full-finetune row runs on H200 (141 GB). The LoRA policy was pushed to vLLM merged.

### opt-gpt-oss, LoRA: gpt-oss-20b on GSM8K

LoRA (r 16, attention projections, lr 1e-5), up to 1024 tokens, 2x H200 on Hugging Face Jobs, public head `zhuyksir/EAGLE3-gpt-oss-20b-bf16` served 3 tokens deep and trained online, pushed every 2nd step. 4 launches a side in the headline, 3 in the ablation.

| Arm | n | samples/s/GPU | vs plain | reward | logprob gap | length |
|---|--:|--:|--:|--:|--:|--:|
| plain (base) | 4 | 0.873 ± 0.035 | 1.00x | 0.881 | 0.01981 | 304 |
| online public head + async | 4 | 1.516 ± 0.063 | 1.74x (means) | 0.895 | 0.01953 | 306 |

Judge kit (medians): base 0.8845, head 1.5203, speedup 1.719, noise margin 0.101; reward head median 0.894 against a floor of 0.838; logprob gap 0.01953 against a ceiling of 0.02195; length 306.1 against a floor of 283.9; workload passes.

| Arm | n | samples/s/GPU | step gain | cumulative vs plain | reward | gap |
|---|--:|--:|--:|--:|--:|--:|
| plain (headline job) | 4 | 0.873 ± 0.035 | | 1.00x | 0.881 | 0.01981 |
| frozen public head (server flag only) | 3 | 0.984 ± 0.042 | +13% | 1.13x | 0.846 | 0.01987 |
| + online draft training (sync) | 3 | 0.979 ± 0.078 | -0.5% | 1.12x | 0.873 | 0.02002 |
| + one-step async | 3 | 1.659 ± 0.032 | +69% | 1.90x | 0.881 | 0.01923 |

- The async gain is the whole gain. A plain step is about 9 s, of which about 4.4 s is rollout (completions average 300 tokens); with the overlap the rollout hides behind training and the step is trainer-bound at about 5 s.
- Online training of the public head does not pay off here: acceptance length moves from 2.04 to 2.07 (2.08 to 2.10 under async), and the sync arm is level with the frozen one (speedup 1.000, margin 0.164).
- Judge kit, online async over online sync: speedup 1.771, noise margin 0.077, all checks pass.
- Caveat: the async arm measured 1.516 in the headline job and 1.659 in the ablation job (different nodes), so the cumulative column mixes two jobs and its 1.90x is not a clean number. Within each job the comparison is clean (headline 1.72x median; ablation async over sync 1.77x).
- The draft push route works on gpt-oss under vLLM's Model Runner V2: `draft/ce` fell from 8.61 to 7.72 and `draft/top1` rose from 0.438 to 0.467 over a 4-step smoke run.
- The judges' rerun (2 plain and 2 async launches in 30 minutes) was projected at about 19 to 22 minutes on H200 including the cold 42 GB model download.

### opt-gemma, LoRA: Gemma 4 26B-A4B on GSM8K

`google/gemma-4-26B-A4B-it` (rev `4d7ae498`), LoRA (r 16), lr 1e-5, 16 completions a step (4 prompts x 4), up to 1024 tokens, 12 steps measured on steps 3 to 12, 2x H200 on Hugging Face Jobs, vLLM 0.32.0. The draft is Google's released MTP drafter `google/gemma-4-26B-A4B-it-assistant` (rev `6e5aaaf4`), served frozen 3 tokens deep (vLLM `gemma4_mtp`). 3 interleaved launches a side, one job per pair.

| Pair (kit medians) | Base | Head | Speedup | Noise margin | Reward (head / floor) | Logprob gap (head / ceiling) | Length (head / floor) |
|---|--:|--:|--:|--:|--:|--:|--:|
| MTP drafter + async vs plain (headline) | 0.6631 | 1.3417 | 2.02x | 0.104 | 0.800 / 0.755 pass | 0.00776 / 0.00856 pass | 729 / 684 pass |
| MTP drafter alone, sync (strictly on-policy) vs plain | 0.6542 | 0.9212 | 1.41x | 0.031 | 0.781 / 0.738 pass | 0.00776 / 0.00876 pass | 724 / 687 pass |

- Workload passes in both pairs. Means in samples/s/GPU: plain 0.660 ± 0.005 and 0.653 ± 0.006, drafter + async 1.343 ± 0.054, drafter alone 0.923 ± 0.006.
- The released drafter alone gives 1.41x (a server flag the base commit supports). The async overlap adds 1.46x on top (0.921 to 1.342), which is our change; 2.02x in total.
- Judges' rerun: base, base, head, head was about 18 minutes (plain 258 to 262 s warm, entry 182 to 188 s warm).
- A 4-step smoke (n=1) gave 1.85x with acceptance 3.3 to 3.5 of 4 and logprob gap 0.0086 against 0.0090.

## 6. The thesis: a matched drafter as a free byproduct of RL

Speculative decoding needs a draft model matched to the target. Today that is a separate distillation project per release and per checkpoint. If the draft head is trained inside the RL loop, on the hidden states the trainer is already computing, the run produces a policy and a draft head that was trained against exactly that policy.

Numbers that support it, all from our runs:

| Fact | Value |
|---|---|
| Cost of live draft training to the RL run | None on Qwen3-4B: the run is 2.61x faster overall, and the draft update (1.40 s on average) runs while the server generates |
| Head acceptance on GSM8K, k=5, vLLM, greedy, 400 prompts | 2.61 tokens per verify step for our task-trained head, 1.97 for the public head |
| Decode at concurrency 1 (same setup) | 483 tok/s with our head, 371 with the public head, 247 with no draft: about 2x |
| Acceptance during RL on Qwen3-4B | Stays at about 2.85 tokens per verify step (the head tracks the policy) |
| Drift of the policy between pushes | Small enough that acceptance does not decay, which is also why a frozen head was nearly as good over the 12-step LoRA runs (Ministral, gpt-oss) |

What this means:

- **Open-weights releases can ship with a drafter on day one.** People running a model at home usually serve one request at a time, which is where speculation helps most: about 2x at concurrency 1 on H200 for the 4B model, and a further +28% to +41% over a fixed chain on our engine with a dynamic tree (section 7).
- **Inference providers can sell a high-tokens-per-second tier** to customers who pay for latency, using the same head. Low-concurrency lanes stop being a cost problem.
- **The drafter never goes stale.** Every RL checkpoint has a drafter trained with it in the same loop, with no distillation step per checkpoint.

An honest limit on how much of the benefit is "free": on the 12-step LoRA runs (Ministral, gpt-oss) a frozen public head did as well as the online one (and on Gemma and Glimmer the released drafters are frozen, with no online training at all), so the online part earned its keep mainly on the full-fine-tuning Qwen3-4B run, where it added +4.2% (public head) and +8.3% with our own head. The Ministral and gpt-oss full-finetune rows train the head online too, but we ran no frozen-head arm on them, so we cannot say how much it adds there. Longer or higher-learning-rate runs are where tracking should matter more, and we have not measured them.

## 7. Research track: dynamic trees (not in the entries)

Instead of a fixed chain of k draft tokens, a dynamic tree chooses its shape per step from the per-GPU verify-cost curve, stopping early on unbalanced branches, with the per-step node count N chosen from that curve.

### Our engine, H200, frozen public head, GSM8K (tok/s)

| Concurrency | chain3 | dynamic tree, lag stop | dynamic tree, no stop |
|--:|--:|--:|--:|
| 1 | 165 | 212 (+28%) | 233 (+41%) |
| 8 | 1285 | 1513 (+18%) | 1505 (+17%) |
| 32 | 4469 | 4614 (+3.2%) | 4628 (+3.6%) |
| 64 | 7360 | 7559 (+2.7%) | 7469 (+1.5%) |

- The earlier version (v2, per-level host reads for early stopping) lost at concurrency 8 and above: -5.6%, -9.6% and -7.9% at 8, 32 and 64, and gained only +8.8% at 1. The loss came from the draft step (6.8 ms against 3.1 ms for the chain at c=8), not from vocabulary size. Removing the per-level host reads brought the c=8 draft step to 2.50 ms (no stop) and 3.44 ms (lag stop), against 2.84 ms for the chain. With that, the tree wins at every concurrency on Hopper.
- Earlier GPUs show the same pattern, dynamic tree against the frozen public chain3 at concurrency 1 / 8 / 32-64: L4 1.60x / 1.28x / 1.15-1.22x, A10G 1.69x / 1.28x / 1.14-1.23x.
- Each result comes from a single short job (v3: 5 minutes), so the +1.5% to +4% cells at c=32 and c=64 are within run-to-run noise.

### Inside SGLang 0.5.22 (H200, same 4B model)

A native-state switcher (about 240 lines) picks between SGLang's own chain and tree states from the measured verify curve. It ties the best fixed chain:

| Arm (own head unless marked) | tok/s c=1 | c=8 | c=32 | drain time, 16 requests (s) |
|---|--:|--:|--:|--:|
| plain | 279 | 2027 | 7169 | 8.34 |
| chain k=3 | 471 | 3205 | 9728 | 4.44 / 4.1 |
| chain k=5 | 519 | 3274 | 9237 | 4.02 / 4.62 |
| switcher | 588 | 3441 | 9355 | 4.07 / 3.87 |
| chain k=3, public head | 471 | 2741 | 8572 | 5.12 / 5.21 |

- Run-to-run noise (about 0.3 to 0.4 s on drains) is as large as the gap between the switcher and the best chain, so we call it a tie.
- Why: on H200 at 4B, verify takes only 3.6 to 5.5 ms, so a tree's extra cost outweighs its acceptance gain. Trees pay where verify is slow relative to the draft: slower GPUs (L4, A10G), long contexts, bigger targets.
- Our own head beats the public head by 20 to 25% on drain time under SGLang (c=32: 9728 against 8572 tok/s at k=3; 2.49 against 2.05 tokens per step).
- Why this is not in the entries: Halo can push online draft weights only to vLLM, and `online.py` is vLLM-only. SGLang has no draft-update route for a separate EAGLE-3 head.

## 8. Limitations

- opt-meta's main row is LoRA. Muse Glimmer has full-finetune configs, so under the organizer's rule that row is at risk. Our four full-finetune attempts each failed at least one check (section 2).
- `halo_commit` is null in the result rows of all five tracks. The reference `rl_metrics.py` reads it with `git rev-parse` in the tree it scores (`find_tree_commit`) and returns None for a tree without `.git`. Our jobs run each commit from a `git archive` export, which has no `.git`, so the field stays empty. The job logs name the staged commits (for example `staged 1c5f080f (head) and db5cca3f (base)`). We did not patch the field by hand.
- The headline speedups include one step of rollout staleness (on Ministral, on the share of rounds the controller makes async). Strictly on-policy gains: 1.70x (Qwen3-4B), 1.406x (Ministral, online draft) and 1.39x (Glimmer, frozen drafter). We did not run an on-policy arm on the gpt-oss and Gemma full-finetune rows. At a much higher learning rate the lag would matter more; every full-finetune row uses lr 1e-6, the Glimmer LoRA row 1e-5.
- On Ministral, always-async failed the reward check (0.169 against 0.1875). The entry uses the auto controller, which passes, but its speed varies by launch (0.775 to 0.885) and rests on one job of 3 launches.
- Reward margins are small on some rows: Gemma 0.833 against a floor of 0.821; Ministral's ratio-0 and ratio-0.25 jobs 0.206 and 0.2125 against 0.200. The Gemma tuned run failed at 0.825 against 0.834. The reward floor moves with the spread of each job's plain launches.
- On gpt-oss the launch-to-launch spread is large (noise margin 0.51), and only 2 to 8 of 20 steps a launch carry a nonzero gradient.
- Reward means differ between arms within noise on Qwen3-4B (+0.014 against a standard error of about 0.017), and the kit's checks pass; we have not shown the training curves are equivalent beyond 10 to 20 steps.
- One config per model, one task each, one GPU type per track, vLLM only, one node.
- Ablation rows come from separate jobs from the headline. Cross-job spread is visible (Ministral LoRA plain 3.7%, gpt-oss LoRA async 1.516 against 1.659). The Glimmer ablation is from the first config and its ratios differ from the final pairs. The gpt-oss and Gemma full-finetune rows have no ablation; the evidence for which part does what on those models comes from the superseded LoRA runs.
- The drafters for Gemma (MTP) and Glimmer (DFlash) are released heads served frozen; Halo trains EAGLE-3 heads only. The speculation itself is a server flag there, and the async overlap is the part that is ours.
- opt-meta first failed the reward check at 16 samples a step (2.51x) and passes at 24 a step and 10 steps (1.97x); the pass depends on the larger sample count, and we have not shown a failure was a drafter or staleness effect either way.
- The environmental-trainer port is not measured on GPU.
- Online draft training was not shown to help on the two 12-step LoRA runs. Its measured value is on the Qwen3-4B full fine-tuning run.
- The Qwen3-4B result uses our own task-trained head, `head-full1`, trained offline on this task. It must be public on the Hub at the cutoff and is not public at the time of writing. The entry's draft config holds a placeholder for its repo and revision until then. The other tracks use public or released heads.
- Speculation needs prefix caching off, on every arm.
- The dynamic-tree results are measured on a decode engine with a frozen public head, not inside RL, and each result is a single job.

## 9. Platforms used

What each track's manifest says it used (`partner.used`):

| Track | Partner tracks | What ran where (manifest text) |
|---|---|---|
| opt-hf | modal, lovable | Modal: every GPU run (2x H100 containers): the PoC runs, the headline and ablation measurements, and the Qwen3-4B EAGLE-3 data generation and head training. Hugging Face Jobs (not a partner track): Bonsai draft-head training on H200; disclosed in the writeup. Lovable hosts the public writeup. |
| opt-mistral | modal, lovable | Modal: the earlier LoRA runs of this track (2x H100: smoke, two headlines, ablation, $19.50). Hugging Face Jobs (not a partner track): the full-finetune runs (2x H200: smoke, always-async, on-policy, ratio-0.25 and auto-ratio jobs). Lovable hosts the public writeup. |
| opt-gpt-oss | modal, lovable | Modal: the full-finetune runs of this entry (3x H200: two smokes and the headline, about $15). Hugging Face Jobs (not a partner track): the earlier LoRA benchmark. Lovable (a best-use track) hosts the public writeup. |
| opt-gemma | modal, lovable | Modal: the full-finetune runs of this entry (4x H200: smoke and headline, about $15). Hugging Face Jobs (not a partner track): our earlier LoRA benchmark. Lovable hosts the public writeup. |
| opt-meta | lovable | Hugging Face Jobs (not a partner track): every GPU run (h200x2: 1 trainer + 1 vLLM server per job), about $28 for this track (first smoke, headline and ablation about $14.5; the rerun's two jobs about $13.4). Lovable hosts the writeup. |

- opt-mistral's main row (the full fine-tune) ran on Hugging Face Jobs, not Modal. Its Modal use is the superseded LoRA runs.
- opt-meta's full-finetune attempts (none in the entry) ran on Hugging Face Jobs (`h200x8`) and, for workload B, on Modal (8x H200). The manifest row above lists the LoRA entry's platforms.
- Lovable hosts this writeup.
- Hugging Face Hub: pinned pulls of models, public heads and datasets.

### Modal

| Run | GPUs | Cost |
|---|---|--:|
| Billed Nov 28 to Dec 7, all apps of this work (table below) | see below | about $140.6 |
| opt-gpt-oss full fine-tune: two smokes and the headline | 3x H200 | about $15 (manifest) |
| opt-gemma full fine-tune: smoke | 4x H200 | $3.91 |
| opt-gemma full fine-tune: headline | 4x H200 | $11.12 |
| Gemma MoE autotune and draft-depth calibration | 1x H200 | $3.96 |
| Gemma depth + kernels + pipelined push run (section 4) | 4x H200 | $10.72 |
| opt-gemma auto-ratio rerun (2 of 3 head launches, section 4) | 4x H200 | $10.26 |
| opt-meta full fine-tune, workload B: base job and head job | 8x H200 | about $15.9 |
| opt-hf adaptive-verification and k=4 jobs | 2x H200 | not recorded |
| **Total after Dec 7** | | **not recorded** |

Billed amounts from `modal billing report` for Nov 28 to Dec 7, by app. Other projects' Modal apps on the same account are excluded. Modal gave 2x H100 on demand with Halo's Hopper image; each job had a hard timeout to bound spend.

| Modal app group | What | Billed |
|---|---|--:|
| online-e2e, opt-hf final | headline-v2 and ablation job | $7.75 |
| online-e2e, opt-hf | failed ablation attempt | $1.91 |
| online-e2e, opt-hf | async smoke and long smoke | $1.09 + $1.82 |
| online-e2e, opt-mistral | LoRA: smoke $1.80, headline before the fix $6.56, ablation $5.50, headline rerun $5.69 | $19.55 |
| online-e2e, earlier PoC runs | drift, replay, combo, entry and related runs, the remainder of the app's $97.72 | about $65.6 |
| draftdata | Qwen3-4B draft data generation | $13.64 |
| drafttrain, draft-ft, draft-train | head training ($5.77 + $4.35 + $2.97) | $13.09 |
| tree-paradigm | dynamic-tree research | $4.23 |
| spec-smoke, server-profile, dense-smoke, core-g1, online-check-* | smoke and probe runs | $4.08 + $2.67 + $1.82 + $1.80 + $1.49 |
| **Total, Nov 28 to Dec 7** | | **about $140.6** |

### Hugging Face Jobs (not a partner track)

Job runtime times the published flavor rate (h200 $5/h, h200x2 $10/h, h200x8 $40/h, l4x1 $0.80/h, a10g-small $1/h).

| Hugging Face Jobs group | Flavor | Cost |
|---|---|--:|
| opt-gpt-oss LoRA: two smokes, headline before and after the fix, ablation (142 min) | `h200x2` | $23.72 |
| SGLang research (`sgl-*`) | h200, l4 | $3.54 + $2.23 |
| Dynamic-tree engine research | h200, l4 and a10g | $1.21 + about $3.2 |
| Draft-head experiment | h200 | $4.74 |
| opt-gemma LoRA: smoke about $2.2, headline job 27 min about $4.4, drafter-only job 29 min about $4.9 | `h200x2` | about $11.5 |
| opt-meta: smoke, headline and ablation (87 min) | `h200x2` | about $14.5 |
| opt-meta rerun: two judged pairs (39 and 42 min) | `h200x2` | about $13.4 |
| **Subtotal before the Ministral full-finetune jobs** | | **about $78** |
| opt-mistral full fine-tune: auto-ratio job (`6b1d322acc12545d6565478f`) | `h200x2` | about $4.70 |
| opt-mistral full fine-tune: smoke, always-async, on-policy and ratio-0.25 jobs | `h200x2` | not recorded |
| opt-meta full fine-tune: always-async 3+3 job, auto-ratio head job, workload A job | `h200x8` | about $16 + $7.3 + $7.5 |
| **Total** | | **not recorded** |

## 10. Reproduce

Runs use `modal run research/g2-poc/g2_poc.py::main --setting <name> --go` on Modal, or the HF Jobs drivers. The base commit is run with the same config file copied in unchanged. Each launch gets a fresh vLLM 0.32.0 server on the first GPU and is scored with the base checkout's `rl_metrics.py grpo-online --gpus <n>`, then judged with the kit's `judging.judge_rl_point`. Each track's `competition/submission.yaml` holds the judges' exact command, server flags and GPU count.

| Track | Branch | Run |
|---|---|---|
| Shared engine and harness | `core` | Every engine change and the measurement harness, model-agnostic; each track branch is `core` plus its manifest, configs and results (`research/STRUCTURE.md`). CPU tests: `pytest -n 2 tests/cpu`. |
| opt-hf | `entry-async` | `modal run research/g2-poc/g2_poc.py::main --setting headline --go`, and `--setting ablation`. The entry's own launch: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo-long12.yaml --output_dir=<empty dir> --vllm_server_timeout=900` against a fresh server (flags in the manifest notes). About 5 minutes a launch. |
| opt-mistral | `opt-ministral` | `bash research/g2-poc/hf_jobs.sh ministral fullauto` (one `h200x2` HF job). The entry's own launch runs the head converter, then `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/ministral3-8b-draft-econ-online-auto.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/ministral3-8b-online-grpo-full12.yaml --output_dir=<empty dir> --vllm_server_timeout=900`. Raw data: `research/g2-poc/results/ministral-fullauto/`, `ministral-fullratio/`, `ministral-fullsync/`, `ministral-fullheadline/`. |
| opt-gpt-oss | `opt-gpt-oss` | One Modal job: `research/g2-poc/g2_poc.py --setting gptoss_fullheadline`. The judges' command: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-draft-async.yaml CUDA_VISIBLE_DEVICES=1,2 torchrun --standalone --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=<empty dir> --vllm_server_timeout=900 --attn_implementation=flex_attention`. Raw data: `research/g2-poc/g2_poc_gptoss_fullheadline_result_20261211-234757.json`. |
| opt-gemma | `opt-gemma` | One Modal job: `research/g2-poc/g2_poc.py --setting gemma_fullheadline` (`G2_TARGET=gemma`). The judges' command: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-draft-async.yaml CUDA_VISIBLE_DEVICES=1,2,3 torchrun --standalone --nproc_per_node=3 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-grpo-full12.yaml --output_dir=<empty dir> --vllm_server_timeout=900`. Raw data: `research/g2-poc/g2_poc_gemma_fullheadline_result_20261212-043300.json`. |
| Gemma tuning (not in the entry) | `gemma-tune` | `research/g2-poc/g2_poc_gemma_autotune_result_20261212-070341.json` (MoE tune and depth calibration) and `research/g2-poc/g2_poc_gemma_fullauto_result_20261212-130801.json` (the 1.938x run). |
| opt-meta | `opt-meta` | `bash research/g2-poc/glimmer_hf.sh smoke`, `headline` or `ablation` (the final pairs are the settings `glimmer_headline2` and `glimmer_sync`); `python3 research/g2-poc/hfjob_collect.py glimmer <stage> <job id>` and `hfjob_report.py` print the tables. The judges' command: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/glimmer-30b-draft-async.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/glimmer-30b-online-grpo-lora10.yaml --output_dir=<empty dir>`, with the server and trainer started together. |
| Earlier LoRA runs | track branches | opt-mistral: `G2_BASE_TREE=<base> modal run research/g2-poc/g2_poc.py::main --setting ministral_headline --go`, and `--setting ministral_ablation`. opt-gpt-oss: `bash research/g2-poc/gptoss_hf.sh smoke`, `headline` or `ablation`. opt-gemma: `bash research/g2-poc/gemma_hf.sh smoke`, `headline` or the drafter-only stage; `python3 research/g2-poc/hfjob_collect.py <track> <stage> <job id>` prints the tables. |
| Environmental port | `env-async` | `research/env-async/DESIGN.md`. Not measured on GPU. |
| Dynamic trees | private research branches `tree-paradigm` (our engine) and `sglang-switch` | Result folders `results/h200-v3`, `results/h200-v2`, `results/h200-switch-v2`. Not part of any entry. |

Raw results and logs per track are in `research/g2-poc/results/` and `research/g2-poc/` on each track branch (opt-hf: `headline-v2/`, `ablation/`, `async-smoke/`) and the `RESULTS*.md` files next to them.

## 11. Third-party materials

- Models and data: Qwen3-4B-Instruct-2507 (Qwen), Ministral-3-8B-Instruct-2512 (Mistral AI), gpt-oss-20b (OpenAI, as the `unsloth/gpt-oss-20b-BF16` checkpoint), Muse Glimmer 30B (Meta), Gemma 4 26B-A4B-it (Google), DAPO-Math-17k, GSM8K.
- Draft heads we started from: `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` (fine-tuned into our `head-full1`), `flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512` (apache-2.0), `zhuyksir/EAGLE3-gpt-oss-20b-bf16`. Drafters served frozen: `meta-models/Muse-Glimmer-30B-assistant` (DFlash) and `google/gemma-4-26B-A4B-it-assistant` (MTP).
- Methods and code: EAGLE-3 (Li et al., 2025), SpecForge (chain loss adapted), vLLM 0.32 speculative decoding and its drafter update route, vLLM's `benchmark_moe.py` (the MoE tuner builds on it), TRL's GRPO trainer (clipped PPO ratio and vLLM importance-sampling correction), SGLang 0.5.22 for the switcher experiment, the competition's `rl_metrics` and judging kit.
- Coding agents were used for the work: Claude Code (Opus and Sonnet subagents), and a Gemini model as a reasoning partner.

Team lead: @benjamin-levin. The team is listed in `competition/SUBMISSION.md` in the public fork.
