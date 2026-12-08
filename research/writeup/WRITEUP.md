# Online draft training and one-step async RL in Halo

White Circle Halo Competition. Tracks: opt-hf (Qwen3-4B-Instruct-2507), opt-mistral (Ministral-3-8B), opt-gpt-oss (gpt-oss-20b), opt-meta (Muse Glimmer 30B), opt-gemma (Gemma 4 26B-A4B), best-use tracks Modal and Lovable. Research track on dynamic speculation trees, which is not part of the entries.

## Summary

- GRPO spends most of each step generating rollouts. We train an EAGLE-3 draft head live beside the policy, so speculative decoding stays matched to the moving policy, and we overlap rollout and training by one step.
- One shared core and one roughly 120-line async change in Halo's online GRPO trainer, used unchanged on five model families (Qwen, Mistral, OpenAI, Meta, Google).
- Speedups over the unchanged base commit with a plain server, measured with the competition's own `rl_metrics` checks (all four pass on every headline). Rerun minutes are the measured or projected time of the judges' two plain plus two entry launches, within their 30-minute cap:

| Track | Model | GPU | Speedup (medians) | Drafter alone / strictly on-policy | Judges' rerun (min) |
|---|---|---|--:|--:|--:|
| opt-hf | Qwen3-4B-Instruct-2507 | 2x H100 (Modal) | 2.61x | 1.70x (our head, online, sync); frozen public head 1.51x | about 17 (measured startup check) |
| opt-mistral | Ministral-3-8B | 2x H100 (Modal) | 2.39x | 1.41x (frozen head and online sync, same rate) | about 23 |
| opt-gpt-oss | gpt-oss-20b | 2x H200 (HF Jobs) | 1.72x | 1.12x (online sync); frozen public head 1.13x | 19 to 22 |
| opt-meta | Muse Glimmer 30B | 2x H200 (HF Jobs) | 1.97x | 1.39x (frozen DFlash drafter, sync) | about 26 |
| opt-gemma | Gemma 4 26B-A4B | 2x H200 (HF Jobs) | 2.02x | 1.41x (frozen MTP drafter, sync) | about 18 |

- Honest baseline: a frozen public head served by vLLM, which is a server flag and not our work, already gives 1.51x, 1.41x, 1.13x, 1.39x and 1.41x on the five tracks (the drafter-alone column). On opt-meta and opt-gemma the draft is the model's own released drafter, which we serve frozen, so the async overlap is the part that is ours there. Our part is what sits above it, and the ablations below say which part matters on which model.
- opt-meta first measured 2.51x, but that run failed the reward check narrowly; we reran at twice the samples and the final, all-checks-pass number is 1.97x (section 2).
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

### How async stays honest

| Property | How it holds | Measured (Qwen3-4B, 5 async launches, steps 3-12) |
|---|---|---|
| Each round is scored under the weights that sampled it | The trainer's old-policy pass swaps in the step t-1 weights for scoring only | Trainer-vs-engine logprob gap 0.00811 (async) against 0.00842 (plain) |
| One step of staleness is corrected | The PPO ratio exp(log pi_t - log pi_(t-1)) is genuinely clipped (checked against TRL 1.14.2) | Clip fraction 0.108% of loss tokens (largest single step 0.38%) |
| The lag is small | Learning rate 1e-6 | One-step drift 0.0081 nats per token, the same size as the engine gap |
| The overlap hides the rollout | Trainer waits for the prefetched round | Wait 0.74 s on average for a 5.10 s rollout, about 85% hidden |

The same check on the other models: Ministral one-step drift 0.0053 nats beside a 0.0055-nat engine gap, and a trainer wait of 0.9 s per step.

### The batch-shift bug

- The first version of the prefetch trained step t on the batch requested at step t-1 and rolled step 0's batch twice.
- It showed up in the judge kit's reward check. Steps 3 to 12 of the async arm saw different prompts from the plain arm's steps 3 to 12, so the rewards were not comparable.
  - On Ministral the first headline failed the reward check (0.119 against a floor of 0.125). On the batches async actually trained on, plain read 0.108 and async 0.106, so the draft was not at fault.
  - On gpt-oss the first headline failed narrowly (head median 0.8469 against a floor of 0.8488).
- Fix (commit "prefetch: train each step's own batch"): each step trains its own batch, in the sync order, each rolled once. After it the per-step rewards of the two arms line up (both read 0.56 on step 12 of the Ministral run). Every number below comes from reruns on the fixed code. The speedups hardly changed: Qwen3-4B 2.59x before and 2.61x after, Ministral 2.32x before and 2.39x after (the cold step no longer rolls twice), gpt-oss 1.63x before and 1.72x after.

### Startup changes

- The trainer and the vLLM server start together, on different GPUs. The trainer polls the server's liveness route in its startup preflight (up to `--vllm_server_timeout=900`, 240 s by default) before its first request or NCCL group, so the server's compile and graph capture overlap the trainer's imports and model load, and no readiness wait is needed.
- A trimmed `--cudagraph-capture-sizes` list on the server, the same on both arms, which only shortens the server's start. On the later tracks it is 1, 2, 4, 8 and every multiple of 16 up to 512 (Glimmer), or a short list up to 512 (Gemma).
- A persistent compile cache in the harness, rooted by `G2_CACHE_ROOT` for job mounts.
- These change launch time, not what is measured. Measured launch walls (server start, trainer, scoring): Glimmer plain 510 s cold and 417 to 420 s warm, entry 353 s cold and 269 to 277 s warm; Gemma plain 400 s cold and 258 to 262 s warm, entry 242 s cold and 182 to 188 s warm.

## 2. Results per track

All tracks: online GRPO, 16 completions a step (4 prompts x 4 on the LoRA tracks), 12 steps, measured on steps 3 to 12 (opt-meta's final run: 24 completions a step, 10 steps, measured on steps 3 to 10), fresh vLLM 0.32.0 server per launch on GPU 0 beside the trainer on the second GPU, arms interleaved. Table values are means with one sd over launches; the speedups quoted come from the judge kit, which uses medians. The base arm is the unchanged base commit with a plain server and the same config file.

### opt-hf: Qwen3-4B-Instruct-2507 on DAPO-Math-17k

Full fine-tuning, lr 1e-6, up to 2048 tokens, 2x H100 on Modal, 5 repeats per arm in the headline.

| Arm | samples/s/GPU | reward | logprob gap | completion length |
|---|--:|--:|--:|--:|
| plain (base) | 0.584 ± 0.001 | 0.368 | 0.00842 | 1765 |
| online draft, own head, async | 1.522 ± 0.010 | 0.381 | 0.00811 | 1744 |

- Speedup 2.609x, noise margin 1.4%.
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

### opt-mistral: Ministral-3-8B on DAPO-Math-17k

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
- Caveat: plain and async come from the rerun headline job, frozen and online sync from the ablation job. Plain ran 3.7% faster in the rerun than in the first headline job (0.3576 against 0.3448), so cross-job links carry about that much spread. (The kit's median judge gives 2.387x, the cumulative column 2.40x from means.)
- Core fixes this family needed: the multimodal wrapper hides the token ids from the text tower, so the capture arms on the composite model (+8 lines); the tower uses YaRN rotary scaling, which Halo's online head lacked, so the head builds a scaled table from transformers' initializer (+30 lines, matches `Ministral3RotaryEmbedding` to 1e-5); the public head ships in a non-vLLM format and a converter script renames it. All 63 draft CPU tests pass.
- LoRA, not full fine-tuning: full fine-tuning of 8.5B parameters with AdamW needs over 130 GB on the one trainer GPU. The policy is pushed to vLLM merged.

### opt-gpt-oss: gpt-oss-20b on GSM8K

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
- The judges' rerun (2 plain and 2 async launches in 30 minutes) is projected at about 19 to 22 minutes on H200 including the cold 42 GB model download.

### opt-meta: Muse Glimmer 30B on GSM8K

`meta-models/Muse-Glimmer-30B` (rev `1297fd7d`), LoRA (r 16, language-model attention and MLP projections, merged full-weight push each step), lr 1e-5, up to 1024 tokens, 2x H200 on Hugging Face Jobs, vLLM 0.32.0 with the reasoning-effort chat template. The draft is the release's own DFlash drafter, `meta-models/Muse-Glimmer-30B-assistant`, served 15 tokens deep and frozen (acceptance length 4.0 to 5.7 per draft). Halo trains only EAGLE-3 heads, so nothing updates it.

Final run: 24 completions a step (6 prompts x 4), 10 steps, measured on steps 3 to 10 (192 samples), 3 interleaved launches a side, one job per pair.

| Pair (kit medians) | Base | Head | Speedup | Noise margin | Reward (head / floor) | Logprob gap (head / ceiling) | Length (head / floor) |
|---|--:|--:|--:|--:|--:|--:|--:|
| DFlash drafter + async vs plain (39 min job) | 0.3729 | 0.7349 | 1.97x | 0.040 | 0.755 / 0.677 pass | 0.01073 / 0.01212 pass | 506.5 / 467.1 pass |
| DFlash drafter alone, sync (strictly on-policy) vs plain (42 min job) | 0.3682 | 0.5110 | 1.39x | 0.040 | 0.771 / 0.677 pass | 0.01098 / 0.01181 pass | 505.1 / 454.8 pass |

- Workload passes in both pairs. Means in samples/s/GPU: plain 0.370 ± 0.005 and 0.371 ± 0.007, drafter + async 0.739 ± 0.008, drafter alone 0.513 ± 0.005.
- The async overlap adds 1.44x on top of the drafter alone (our part); the drafter alone is a server flag the base commit supports.
- Judges' rerun: plain 417 to 420 s warm, entry 269 to 277 s warm; base, base, head, head is about 26 minutes.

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

### opt-gemma: Gemma 4 26B-A4B on GSM8K

`google/gemma-4-26B-A4B-it` (rev `4d7ae498`), LoRA (r 16), lr 1e-5, 16 completions a step (4 prompts x 4), up to 1024 tokens, 12 steps measured on steps 3 to 12, 2x H200 on Hugging Face Jobs, vLLM 0.32.0. The draft is Google's released MTP drafter `google/gemma-4-26B-A4B-it-assistant` (rev `6e5aaaf4`), served frozen 3 tokens deep (vLLM `gemma4_mtp`). 3 interleaved launches a side, one job per pair.

| Pair (kit medians) | Base | Head | Speedup | Noise margin | Reward (head / floor) | Logprob gap (head / ceiling) | Length (head / floor) |
|---|--:|--:|--:|--:|--:|--:|--:|
| MTP drafter + async vs plain (headline) | 0.6631 | 1.3417 | 2.02x | 0.104 | 0.800 / 0.755 pass | 0.00776 / 0.00856 pass | 729 / 684 pass |
| MTP drafter alone, sync (strictly on-policy) vs plain | 0.6542 | 0.9212 | 1.41x | 0.031 | 0.781 / 0.738 pass | 0.00776 / 0.00876 pass | 724 / 687 pass |

- Workload passes in both pairs. Means in samples/s/GPU: plain 0.660 ± 0.005 and 0.653 ± 0.006, drafter + async 1.343 ± 0.054, drafter alone 0.923 ± 0.006.
- The released drafter alone gives 1.41x (a server flag the base commit supports). The async overlap adds 1.46x on top (0.921 to 1.342), which is our change; 2.02x in total.
- Judges' rerun: base, base, head, head is about 18 minutes (plain 258 to 262 s warm, entry 182 to 188 s warm).
- A 4-step smoke (n=1) gave 1.85x with acceptance 3.3 to 3.5 of 4 and logprob gap 0.0086 against 0.0090.

### Also ported, not measured on GPU: environmental trainer

The same overlap (`rollout_draft_prefetch`, default off) is ported to Halo's environmental GRPO trainer, on branch `env-async`. Its existing `enable_prefetch` had the same batch-shift bug class: a step trained the prompts the loader gave the previous step, a cold step rolled batch 0 twice and the last batch was rolled and never trained. The port keeps each step on its own batch, scores each round under the adapter version that sampled it, and clips the PPO ratio. CPU tests cover it. Two things are untested because they need GPUs: the scoring swap under FSDP2 and expert-parallel shards, and an end-to-end step on Inkling 2. We have no speedup number for it.

## 3. The thesis: a matched drafter as a free byproduct of RL

Speculative decoding needs a draft model matched to the target. Today that is a separate distillation project per release and per checkpoint. If the draft head is trained inside the RL loop, on the hidden states the trainer is already computing, the run produces a policy and a draft head that was trained against exactly that policy.

Numbers that support it, all from our runs:

| Fact | Value |
|---|---|
| Cost of live draft training to the RL run | None on Qwen3-4B: the run is 2.61x faster overall, and the draft update (1.40 s on average) runs while the server generates |
| Head acceptance on GSM8K, k=5, vLLM, greedy, 400 prompts | 2.61 tokens per verify step for our task-trained head, 1.97 for the public head |
| Decode at concurrency 1 (same setup) | 483 tok/s with our head, 371 with the public head, 247 with no draft: about 2x |
| Acceptance during RL on Qwen3-4B | Stays at about 2.85 tokens per verify step (the head tracks the policy) |
| Drift of the policy between pushes | Small enough that acceptance does not decay, which is also why a frozen head is nearly as good over 12 LoRA steps (Ministral, gpt-oss) |

What this means:

- **Open-weights releases can ship with a drafter on day one.** People running a model at home usually serve one request at a time, which is where speculation helps most: about 2x at concurrency 1 on H200 for the 4B model, and a further +28% to +41% over a fixed chain on our engine with a dynamic tree (section 4).
- **Inference providers can sell a high-tokens-per-second tier** to customers who pay for latency, using the same head. Low-concurrency lanes stop being a cost problem.
- **The drafter never goes stale.** Every RL checkpoint has a drafter trained with it in the same loop, with no distillation step per checkpoint.

An honest limit on how much of the benefit is "free": on the 12-step LoRA runs (Ministral, gpt-oss) a frozen public head did as well as the online one (and on Gemma and Glimmer the released drafters are frozen, with no online training at all), so the online part earned its keep mainly on the full-fine-tuning Qwen3-4B run, where it added +4.2% (public head) and +8.3% with our own head. Longer or higher-learning-rate runs are where tracking should matter more, and we have not measured them in the entries.

## 4. Research track: dynamic trees (not in the entries)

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

## 5. Limitations

- The headline speedups include one step of rollout staleness. Strictly on-policy gains are 1.70x (Qwen3-4B), 1.41x (Ministral), 1.12x (gpt-oss), 1.39x (Glimmer, frozen drafter) and 1.41x (Gemma, frozen drafter). At a much higher learning rate the lag would matter more; we measured lr 1e-6 on the full-fine-tuning run and 1e-5 on the LoRA runs.
- Reward means differ between arms within noise (Qwen3-4B +0.014 against a standard error of about 0.017), and the kit's checks pass; we have not shown the training curves are equivalent beyond 12 steps.
- Only 12 steps, one config per model, one task each, one GPU type per track, vLLM only, one trainer process (no TP, CP or PP).
- Ablation rows come from separate jobs from the headline in all five tracks. Cross-job spread is visible (Ministral plain 3.7%, gpt-oss async 1.516 against 1.659). The Glimmer ablation is from the first config and its ratios differ from the final pairs.
- The drafters for Gemma (MTP) and Glimmer (DFlash) are released heads served frozen; Halo trains EAGLE-3 heads only. The speculation itself is a server flag there, and the async overlap is the part that is ours.
- opt-meta first failed the reward check at 16 samples a step (2.51x) and passes at 24 a step and 10 steps (1.97x); the pass depends on the larger sample count, and we have not shown a failure was a drafter or staleness effect either way.
- The environmental-trainer port is not measured on GPU.
- Online draft training was not shown to help on the two 12-step LoRA runs. Its measured value is on the Qwen3-4B full fine-tuning run.
- The Qwen3-4B result uses our own task-trained head, `head-full1`, trained offline on this task. It must be public on the Hub at the cutoff and is not public at the time of writing. The entry's draft config holds a placeholder for its repo and revision until then. The other tracks use public or released heads.
- Speculation needs prefix caching off, on every arm.
- The dynamic-tree results are measured on a decode engine with a frozen public head, not inside RL, and each result is a single job.

## 6. Platforms used

| Platform | What ran | Cost |
|---|---|---|
| Modal (partner track) | All GRPO runs for opt-hf and opt-mistral on 2x H100 containers (proof-of-concept, smoke, headline, ablation), Qwen3-4B EAGLE-3 data generation and head training, and the dynamic-tree and other research runs | About $140.6, billed for Nov 28 to Dec 7, plus later runs |
| Hugging Face Jobs (not a partner track) | opt-gpt-oss, opt-meta and opt-gemma on `h200x2`, SGLang and dynamic-tree research benchmarks on H200, L4 and A10G, a draft-head experiment on H200 | About $78, runtime x list rate (about $38.6 earlier, plus Gemma about $11.5, Glimmer first runs about $14.5 and Glimmer rerun about $13.4) |
| Lovable (partner track) | Hosts this writeup | |
| Hugging Face Hub | Pinned pulls of models, public heads, datasets | |

Modal figures are the billed amounts from `modal billing report` for Nov 28 to Dec 7, by app. Other projects' Modal apps on the same account are excluded. Hugging Face figures are job runtime times the published flavor rate (h200 $5/h, h200x2 $10/h, l4x1 $0.80/h, a10g-small $1/h). Modal gave 2x H100 on demand with Halo's Hopper image; each job had a hard timeout to bound spend.

| Modal app group | What | Billed |
|---|---|--:|
| online-e2e, opt-hf final | headline-v2 and ablation job | $7.75 |
| online-e2e, opt-hf | failed ablation attempt | $1.91 |
| online-e2e, opt-hf | async smoke and long smoke | $1.09 + $1.82 |
| online-e2e, opt-mistral | smoke $1.80, headline before the fix $6.56, ablation $5.50, headline rerun $5.69 | $19.55 |
| online-e2e, earlier PoC runs | drift, replay, combo, entry and related runs, the remainder of the app's $97.72 | about $65.6 |
| draftdata | Qwen3-4B draft data generation | $13.64 |
| drafttrain, draft-ft, draft-train | head training ($5.77 + $4.35 + $2.97) | $13.09 |
| tree-paradigm | dynamic-tree research | $4.23 |
| spec-smoke, server-profile, dense-smoke, core-g1, online-check-* | smoke and probe runs | $4.08 + $2.67 + $1.82 + $1.80 + $1.49 |
| **Total** | | **about $140.6** |

| Hugging Face Jobs group | Flavor | Cost |
|---|---|--:|
| opt-gpt-oss: two smokes, headline before and after the fix, ablation (142 min) | `h200x2` | $23.72 |
| SGLang research (`sgl-*`) | h200, l4 | $3.54 + $2.23 |
| Dynamic-tree engine research | h200, l4 and a10g | $1.21 + about $3.2 |
| Draft-head experiment | h200 | $4.74 |
| Earlier total | | about $38.6 |
| opt-gemma: smoke about $2.2, headline job 27 min about $4.4, drafter-only job 29 min about $4.9 | `h200x2` | about $11.5 |
| opt-meta: smoke, headline and ablation (87 min) | `h200x2` | about $14.5 |
| opt-meta rerun: two judged pairs (39 and 42 min) | `h200x2` | about $13.4 |
| **Total** | | **about $78** |

## 7. Reproduce

All runs use `modal run research/g2-poc/g2_poc.py::main --setting <name> --go` on Modal, or the HF Jobs drivers for gpt-oss, Glimmer and Gemma. The base commit is run with the same config file copied in unchanged. Each launch gets a fresh vLLM 0.32.0 server on the first GPU and is scored with the base checkout's `rl_metrics.py grpo-online --gpus 2`, then judged with the kit's `judging.judge_rl_point`.

| Track | Branch | Run |
|---|---|---|
| Shared engine and harness | `core` | Every engine change and the measurement harness, model-agnostic; each track branch is `core` plus its manifest, configs and results (`research/STRUCTURE.md`). CPU tests: `pytest -n 2 tests/cpu`. |
| opt-hf | `entry-async` | `modal run research/g2-poc/g2_poc.py::main --setting headline --go`, and `--setting ablation`. The entry's own launch is in `competition/SUBMISSION.md`: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo-long12.yaml --output_dir=<empty dir>` against a fresh server (flags in the manifest notes). About 5 minutes a launch. |
| opt-mistral | `opt-ministral` | Export the base commit to a directory, copy `ministral3-8b-online-grpo-lora12.yaml` into it, then `G2_BASE_TREE=<base> modal run research/g2-poc/g2_poc.py::main --setting ministral_headline --go`, and `--setting ministral_ablation`. |
| opt-gpt-oss | `opt-gpt-oss` | `bash research/g2-poc/gptoss_hf.sh smoke`, `headline` or `ablation` (submits one `h200x2` HF job); `python3 research/g2-poc/hfjob_collect.py gptoss <stage> <job id>` and `hfjob_report.py` print the tables. The judges' command: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-draft-async.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-grpo-lora12.yaml --output_dir=<empty dir>`. |
| opt-meta | `opt-meta` | `bash research/g2-poc/glimmer_hf.sh smoke`, `headline` or `ablation` (the final pairs are the settings `glimmer_headline2` and `glimmer_sync`); `python3 research/g2-poc/hfjob_collect.py glimmer <stage> <job id>` and `hfjob_report.py` print the tables. The judges' command: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/glimmer-30b-draft-async.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/glimmer-30b-online-grpo-lora10.yaml --output_dir=<empty dir>`, with the server and trainer started together. |
| opt-gemma | `opt-gemma` | `bash research/g2-poc/gemma_hf.sh smoke`, `headline` or the drafter-only stage (one `h200x2` HF job each); `python3 research/g2-poc/hfjob_collect.py gemma <stage> <job id>` prints the tables. The judges' command is in `competition/submission.yaml` on that branch. |
| Environmental port | `env-async` | `research/env-async/DESIGN.md`. Not measured on GPU. |
| Dynamic trees | private research branches `tree-paradigm` (our engine) and `sglang-switch` | Result folders `results/h200-v3`, `results/h200-v2`, `results/h200-switch-v2`. Not part of any entry. |

Raw results and logs per track are in `research/g2-poc/results/` (opt-hf: `headline-v2/`, `ablation/`, `async-smoke/`) and the `RESULTS*.md` files next to them.

## 8. Third-party materials

- Models and data: Qwen3-4B-Instruct-2507 (Qwen), Ministral-3-8B-Instruct-2512 (Mistral AI), gpt-oss-20b (OpenAI), Muse Glimmer 30B (Meta), Gemma 4 26B-A4B-it (Google), DAPO-Math-17k, GSM8K.
- Draft heads we started from: `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` (fine-tuned into our `head-full1`), `flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512` (apache-2.0), `zhuyksir/EAGLE3-gpt-oss-20b-bf16`. Drafters served frozen: `meta-models/Muse-Glimmer-30B-assistant` (DFlash) and `google/gemma-4-26B-A4B-it-assistant` (MTP).
- Methods and code: EAGLE-3 (Li et al., 2025), SpecForge (chain loss adapted), vLLM 0.32 speculative decoding and its drafter update route, TRL's GRPO trainer (clipped PPO ratio and vLLM importance-sampling correction), SGLang 0.5.22 for the switcher experiment, the competition's `rl_metrics` and judging kit.
- Coding agents were used for the work: Claude Code (Opus and Sonnet subagents), and a Gemini model as a reasoning partner.

Team lead: @benjamin-levin. The team is listed in `competition/SUBMISSION.md` in the public fork.
