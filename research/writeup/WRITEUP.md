# Online draft training and one-step async RL in Halo

White Circle Halo Competition. Tracks: opt-hf (Qwen3-4B-Instruct-2507), opt-mistral (Ministral-3-8B), opt-gpt-oss (gpt-oss-20b), opt-meta (Muse Glimmer 30B, in progress), best-use tracks Modal and Lovable. Research track on dynamic speculation trees, which is not part of the entries.

## Summary

- GRPO spends most of each step generating rollouts. We train an EAGLE-3 draft head live beside the policy, so speculative decoding stays matched to the moving policy, and we overlap rollout and training by one step.
- One shared core and one roughly 120-line async change in Halo's online GRPO trainer, used unchanged on three model families so far.
- Speedups over the unchanged base commit with a plain server, measured with the competition's own `rl_metrics` checks (all four pass on every headline):

| Track | Model | GPU | Speedup (medians) | Strictly on-policy |
|---|---|---|--:|--:|
| opt-hf | Qwen3-4B-Instruct-2507 | 2x H100 (Modal) | 2.61x | 1.70x |
| opt-mistral | Ministral-3-8B | 2x H100 (Modal) | 2.39x | 1.41x (frozen head and online sync, same rate) |
| opt-gpt-oss | gpt-oss-20b | 2x H200 (HF Jobs) | 1.72x | 1.12x |
| opt-meta | Muse Glimmer 30B | | in progress | |

- Honest baseline: a frozen public head served by vLLM, which is a server flag and not our work, already gives 1.51x, 1.41x and 1.13x on the three tracks. Our part is what sits above it, and the ablations below say which part matters on which model.
- The idea we want to put forward: when the draft head is trained inside the RL loop, a matched speculative-decoding draft model comes out of RL as a free byproduct.

## 1. What we built

### Shared core (spec-core)

- A family-agnostic draft configuration (`rollout_draft_*`), checked against the server at startup and switched on from one YAML file (`HALO_ROLLOUT_DRAFT`). The base commit ignores it and runs the same launch line.
- Online EAGLE-3 draft training (`halo/models/draft/`, `halo/trainers/grpo/rollout/draft_sync.py`). The head trains on the hidden states that the trainer's own loss forward already computes, with the chain loss adapted from SpecForge, and is pushed into vLLM's drafter through its draft-weight update route every few policy pushes (every 4th on Qwen3-4B, every 2nd on gpt-oss).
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

## 2. Results per track

All tracks: online GRPO, 16 completions a step (4 prompts x 4 on the LoRA tracks), 12 steps, measured on steps 3 to 12, fresh vLLM 0.32.0 server per launch on GPU 0 beside the trainer on the second GPU, arms interleaved. Table values are means with one sd over launches; the speedups quoted come from the judge kit, which uses medians. The base arm is the unchanged base commit with a plain server and the same config file.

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

### opt-meta: Muse Glimmer 30B

**PLACEHOLDER. This section is filled when the run finishes.** It will hold the same four elements as the sections above: headline table with the judge checks, ablation (server flag only against ours), caveats, and cost.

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

An honest limit on how much of the benefit is "free": on the 12-step LoRA runs (Ministral, gpt-oss) a frozen public head did as well as the online one, so the online part earned its keep mainly on the full-fine-tuning Qwen3-4B run, where it added +4.2% (public head) and +8.3% with our own head. Longer or higher-learning-rate runs are where tracking should matter more, and we have not measured them in the entries.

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

- The headline speedups include one step of rollout staleness. Strictly on-policy gains are 1.70x (Qwen3-4B), 1.41x (Ministral) and 1.12x (gpt-oss). At a much higher learning rate the lag would matter more; we measured lr 1e-6 on the full-fine-tuning run and 1e-5 on the LoRA runs.
- Reward means differ between arms within noise (Qwen3-4B +0.014 against a standard error of about 0.017), and the kit's checks pass; we have not shown the training curves are equivalent beyond 12 steps.
- Only 12 steps, one config per model, one task each, one GPU type per track, vLLM only, one trainer process (no TP, CP or PP).
- Ablation rows come from separate jobs from the headline in all three tracks. Cross-job spread is visible (Ministral plain 3.7%, gpt-oss async 1.516 against 1.659).
- Online draft training was not shown to help on the two 12-step LoRA runs. Its measured value is on the Qwen3-4B full fine-tuning run.
- The Qwen3-4B result uses our own task-trained head, `head-full1`, trained offline on this task. It must be public on the Hub at the cutoff and is not public at the time of writing. The entry's draft config holds a placeholder for its repo and revision until then. The other two tracks use public heads.
- Speculation needs prefix caching off, on every arm.
- The dynamic-tree results are measured on a decode engine with a frozen public head, not inside RL, and each result is a single job.
- The opt-meta results are not yet in this writeup.

## 6. Platforms used

| Platform | What ran | Cost |
|---|---|---|
| Modal (partner track) | All GRPO runs for opt-hf and opt-mistral on 2x H100 containers (proof-of-concept, smoke, headline, ablation), Qwen3-4B EAGLE-3 data generation and head training, and the dynamic-tree and other research runs | About $140.6, billed |
| Hugging Face Jobs (not a partner track) | opt-gpt-oss on `h200x2`, SGLang and dynamic-tree research benchmarks on H200, L4 and A10G, a draft-head experiment on H200 | About $38.6, runtime x list rate |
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
| **Total** | | **about $38.6** |

The opt-meta job is running on Hugging Face Jobs and is not yet counted.

## 7. Reproduce

All runs use `modal run research/g2-poc/g2_poc.py::main --setting <name> --go` on Modal, or the HF Jobs driver for gpt-oss. The base commit is run with the same config file copied in unchanged. Each launch gets a fresh vLLM 0.32.0 server on the first GPU and is scored with the base checkout's `rl_metrics.py grpo-online --gpus 2`, then judged with the kit's `judging.judge_rl_point`.

| Track | Branch | Run |
|---|---|---|
| opt-hf | `entry-async` | `modal run research/g2-poc/g2_poc.py::main --setting headline --go`, and `--setting ablation`. The entry's own launch is in `competition/SUBMISSION.md`: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo-long12.yaml --output_dir=<empty dir>` against a fresh server (flags in the manifest notes). About 5 minutes a launch. |
| opt-mistral | `opt-ministral` | Export the base commit to a directory, copy `ministral3-8b-online-grpo-lora12.yaml` into it, then `G2_BASE_TREE=<base> modal run research/g2-poc/g2_poc.py::main --setting ministral_headline --go`, and `--setting ministral_ablation`. |
| opt-gpt-oss | `opt-gpt-oss` | `bash research/g2-poc/gptoss_hf.sh smoke`, `headline` or `ablation` (submits one `h200x2` HF job); `python3 research/g2-poc/gptoss_collect.py <stage> <job id>` and `gptoss_report.py` print the tables. The judges' command: `HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-draft-async.yaml torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-grpo-lora12.yaml --output_dir=<empty dir>`. |
| opt-meta | `opt-meta` | PLACEHOLDER, filled with the section 2 results. |
| Dynamic trees | private research branches `tree-paradigm` (our engine) and `sglang-switch` | Result folders `results/h200-v3`, `results/h200-v2`, `results/h200-switch-v2`. Not part of any entry. |

Raw results and logs per track are in `research/g2-poc/results/` (opt-hf: `headline-v2/`, `ablation/`, `async-smoke/`) and the `RESULTS*.md` files next to them.

## 8. Third-party materials

- Models and data: Qwen3-4B-Instruct-2507 (Qwen), Ministral-3-8B-Instruct-2512 (Mistral AI), gpt-oss-20b (OpenAI), Muse Glimmer 30B (Meta), DAPO-Math-17k, GSM8K.
- Draft heads we started from: `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` (fine-tuned into our `head-full1`), `flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512` (apache-2.0), `zhuyksir/EAGLE3-gpt-oss-20b-bf16`.
- Methods and code: EAGLE-3 (Li et al., 2025), SpecForge (chain loss adapted), vLLM 0.32 speculative decoding and its drafter update route, TRL's GRPO trainer (clipped PPO ratio and vLLM importance-sampling correction), SGLang 0.5.22 for the switcher experiment, the competition's `rl_metrics` and judging kit.
- Coding agents were used for the work: Claude Code (Opus and Sonnet subagents), and a Gemini model as a reasoning partner.

Team lead: @benjamin-levin. The team is listed in `competition/SUBMISSION.md` in the public fork.
