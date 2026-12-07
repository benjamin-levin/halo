# Online draft + async GRPO: results (2026-12-07)

Qwen3-4B-Instruct-2507, online GRPO on DAPO-Math-17k (16 completions a step, up to 2048 tokens, 12 steps). 2xH100 on Modal: GPU 0 trains the policy and the EAGLE-3 draft head, GPU 1 serves rollouts with vLLM. The judges' own `rl_metrics` checks are applied, measured on steps 3 to 12.

## Headline: 2.59x over plain, all four judge checks pass

Five interleaved repeats of each arm. Both arms use the same config file (`qwen3-4b-online-grpo-long12.yaml`). The base is the unchanged base commit with a plain server.

| Arm | samples/s/GPU | reward | logprob gap | completion length |
|---|---|---|---|---|
| plain (base) | 0.578 ± 0.002 | 0.374 | 0.00841 | 1765 |
| online draft, own head, async (head) | **1.498 ± 0.014** | 0.361 | 0.00834 | 1746 |

- **Speedup:** 2.587x, with a noise margin of 1.1%.
- **Judge checks:** all four pass.
  - workload: same config sha and training_args.
  - reward: 0.369 against a floor of 0.343.
  - logprob gap: 0.00833 against a ceiling of 0.00939.
  - length: 1749 against a floor of 1661.
- **Raw data:** `results/headline/`.

## Where the 2.59x comes from

The ablation was a second job with 4 interleaved repeats per arm, on the same config and the same steps 3 to 12 window. All judge checks passed at each link of the chain.

| Arm | samples/s/GPU | step gain | cumulative vs plain | rollout ms/token | reward | gap |
|---|---|---|---|---|---|---|
| plain (headline job) | 0.578 ± 0.002 | | 1.00x | | 0.374 | 0.00841 |
| frozen public head (speculation only, a server flag) | 0.880 ± 0.004 | +52% | 1.52x | 0.219 | 0.416 | 0.00829 |
| + online draft training (public head) | 0.917 ± 0.004 | +4.2% | 1.59x | 0.208 | 0.394 | 0.00830 |
| + own task-trained head (online, sync) | 0.994 ± 0.002 | +8.3% | 1.72x | 0.184 | 0.412 | 0.00819 |
| + one-step async overlap (headline job) | 1.498 ± 0.014 | +51% | **2.59x** | | 0.361 | 0.00834 |

- **What is ours:** the server flag alone gives 1.52x. Everything above it is our work: online drafting, our own head, and async. Together they add **1.70x** on top of the flag (0.880 to 1.498).
- **Biggest single lever:** async overlap. Once speculation has shrunk the rollout, the training time becomes the bottleneck, and the overlap hides it.
- **Gains are small but clear of noise:** online training and our own head each beat their neighbour by more than the 1.0% noise margin. The judge kit's pairwise checks pass for online_public vs frozen_public (1.039x) and online_custom_sync vs online_public (1.086x).
- **Caveat:** plain and async come from the headline job, while the middle three rows come from the ablation job. All five ran on the same config, hardware type and window.
- **Raw data:** `results/ablation/g2_poc_ablation_result_20261207-025254.json`.

## The three pieces

1. **A task-trained draft head** (`head-full1`, an EAGLE-3 layer with 218M parameters), trained offline before the run.
   - Its acceptance length on GSM8K at k=5 is 2.61 tokens per verify step. The public taobao-mnn head reaches 1.97.
   - At c=1 that gives 483 tok/s, against 371 with the public head and 247 with no draft.
   - On H200 under SGLang it drains a batch 20-25% faster than the public head (`tree-paradigm` `results/h200-switch-v2`).
2. **Online draft training.** The draft head trains beside the policy on the trainer GPU and is pushed to the server every 4 steps.
   - It tracks the policy as RL moves it, so acceptance does not decay during training.
   - On this setting acceptance stays at about 2.85 tokens per verify step.
3. **One-step async overlap** (`rollout_draft_prefetch`, in `halo/trainers/grpo/online.py`, about 113 lines).
   - The server generates round t with the weights from t-1, while the trainer trains on round t-1 and then the draft head.
   - Weights are pushed only at round boundaries, so each round comes from a single policy version.
   - The trainer scores each round under the weights that generated it. The logprob gap therefore measures the same trainer-vs-engine gap as in sync mode; the plain and async gaps are equal.
   - Staleness is handled by the clipped PPO ratio.
   - A 5-step smoke run measured 1.44x over the same setup in sync mode.

## The draft model comes for free, and that is a feature in itself

Training the draft head live costs the RL run nothing: in this run speculation pays for itself 2.59 times over. The output of the run is a policy plus a draft head that is already matched to that exact policy. The usual extra step of distilling a drafter for each new checkpoint disappears.

- **Open-weights releases** can ship with a matched draft model on day one. People running models at home usually serve one request at a time, and that is where speculation helps most. On H200 at c=1 the drafted 4B runs at 483 tok/s against 247 plain, about 2x. On our own engine with a dynamic tree it is +28-41% further over the chain at c=1 (`tree-paradigm` `results/h200-v3`).
- **Inference providers** can sell a high-tok/s tier to customers who pay for latency, using the same draft head. Running low-concurrency lanes stops being a cost problem.
- **The drafter never goes stale.** Every RL checkpoint has a drafter trained against that same policy, because both are trained in the same loop.

## Research track: dynamic trees (writeup only, not in the entry)

- **Standalone engine on H200** (frozen public head, GSM8K, tok/s; `tree-paradigm` `results/h200-v3`):

| c | chain3 | dynamic tree, lag stop | dynamic tree, no stop |
|--:|--:|--:|--:|
| 1 | 165 | 212 (+28%) | 233 (+41%) |
| 8 | 1285 | 1513 (+18%) | 1505 (+17%) |
| 32 | 4469 | 4614 (+3%) | 4628 (+4%) |
| 64 | 7360 | 7559 (+3%) | 7469 (+1.5%) |

  - The tree used to lose at c ≥ 8 (v2: −6 to −10%). That came entirely from host reads at each draft level. With those removed, the tree wins at every concurrency.
  - Earlier GPUs show the same pattern: L4 1.60x / 1.28x / 1.15-1.22x and A10G 1.69x / 1.28x / 1.14-1.23x at c = 1 / 8 / 32-64.
- **Inside SGLang 0.5.22** (`sglang-switch`):
  - A native-state switcher (about 240 LoC) picks between SGLang's own chain and tree states from the measured verify curve.
  - On H200 for this 4B model it ties the best fixed chain. Verify takes only 3.6-5.5 ms, so a tree's extra cost outweighs its acceptance gain there.
  - Trees pay off where verify is slow relative to the draft: slower GPUs, long contexts, bigger targets.
- **Why it is not in the entry:** Halo can push online draft weights only to vLLM. SGLang has no draft-update route.

## Reproduce

- `modal run research/g2-poc/g2_poc.py::main --setting headline --go`
- `modal run research/g2-poc/g2_poc.py::main --setting ablation --go`
- Both settings are in `research/g2-poc/kit/e2e_common.py`.
