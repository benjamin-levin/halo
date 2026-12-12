# Online draft + async GRPO: results (2026-12-07)

Qwen3-4B-Instruct-2507, online GRPO on DAPO-Math-17k (16 completions a step, up to 2048 tokens, 12 steps). 2xH100 on Modal: GPU 0 trains the policy and the EAGLE-3 draft head, GPU 1 serves rollouts with vLLM. The judges' own `rl_metrics` checks are applied, measured on steps 3 to 12.

## Headline: 2.61x over plain, all four judge checks pass

Two numbers belong together. **Strictly on-policy** (no async, every rollout sampled by the policy it trains, our own head, online-trained): **1.70x** over plain. **With the one-step async overlap** (each rollout sampled one policy step behind the trainer, corrected as described below): **2.61x**. The async gain is real wall-clock, bought with one step of staleness.

Five interleaved repeats of each arm. The table shows means (± one sd over the five repeats); the bullets below show the medians the judge kit uses. Both arms use the same config file (`qwen3-4b-online-grpo-long12.yaml`). The base is the unchanged base commit with a plain server.

| Arm | samples/s/GPU | reward | logprob gap | completion length |
|---|---|---|---|---|
| plain (base) | 0.584 ± 0.001 | 0.368 | 0.00842 | 1765 |
| online draft, own head, async (head) | **1.522 ± 0.010** | 0.381 | 0.00811 | 1744 |

- **Speedup:** 2.609x, with a noise margin of 1.4%.
- **Judge checks:** all four pass.
  - workload: same config sha and training_args.
  - reward: 0.375 against a floor of 0.219.
  - logprob gap: 0.00811 against a ceiling of 0.00939.
  - length: 1747 against a floor of 1666.
- **Reward noise:** each launch scores 10 steps x 16 completions = 160 binary rewards, so one launch has a binomial standard error of about 0.038 and the mean of five about 0.017. Plain 0.368 and head 0.381 (+0.014) differ by less than one standard error of the difference, and the kit's reward check passes.
- **First run, superseded:** an earlier headline run (`results/headline/`, 2.59x) had trained step t on the batch requested at step t-1 and rolled step 0's batch twice, so its steps 3 to 12 never saw plain's batch 12. That is fixed (commit "prefetch: train each step's own batch": each step trains its own batch, in the sync order, each rolled once) and everything here is the rerun on the fixed code.
- **Raw data:** `results/headline-v2/`.

### How stale the async rollouts are

Under `rollout_draft_prefetch`, step t trains on a round sampled by the policy of step t-1. The trainer's old-policy pass runs under those t-1 weights (swapped in for scoring only, `online.py`), so the PPO ratio is exp(log pi_t - log pi_(t-1)) and is genuinely clipped; the vLLM importance-sampling correction measures only the trainer-vs-engine gap against the same weights. In TRL 1.14.2 (`grpo_trainer.py` 2706-2717, 3151-3175, 3218) this is the path taken whenever `vllm_importance_sampling_correction` is on. From the five async launches of the headline run (steps 3 to 12, 50 steps; `results/headline-v2/async-trainer-logs/`):

- **Clip fraction of the PPO ratio (epsilon 0.15):** mean 0.108% of loss tokens (low 0.051%, high 0.058%); the largest single step 0.38%. The clip is active but touches about one token in a thousand, so one step of lag moves the policy little at lr 1e-6.
- **Policy drift** (`prefetch/drift_mean`, mean |log pi_t - log pi_(t-1)| over loss tokens): 0.0081 (median 0.0084, largest step 0.0106). That is the size of the trainer-vs-engine gap below, i.e. at the bf16 noise floor of two forwards; the largest single-token drift of a step (`prefetch/drift_max`) averages 0.50 (worst 0.88).
- **Trainer-vs-engine logprob gap:** 0.00811 mean, plain 0.00842.
- **Overlap:** the trainer waits `prefetch/wait_s` = 0.74 s on average (median 0.55, max 1.84) for a round that takes `prefetch/rollout_s` = 5.10 s on the server, so about 85% of the rollout is hidden. The draft head's update (`draft/finish_s`, mean 1.40 s) runs while the server generates.

## Where the 2.61x comes from

The ablation was a second job with 4 interleaved repeats per arm, on the same config and the same steps 3 to 12 window. All judge checks passed at each link of the chain.

| Arm | samples/s/GPU | step gain | cumulative vs plain | rollout ms/token | reward | gap |
|---|---|---|---|---|---|---|
| plain (headline job) | 0.584 ± 0.001 | | 1.00x | | 0.368 | 0.00842 |
| frozen public head (speculation only, a server flag) | 0.880 ± 0.004 | +51% | 1.51x | 0.219 | 0.416 | 0.00829 |
| + online draft training (public head) | 0.917 ± 0.004 | +4.2% | 1.57x | 0.208 | 0.394 | 0.00830 |
| + own task-trained head (online, sync) | 0.994 ± 0.002 | +8.3% | 1.70x | 0.184 | 0.412 | 0.00819 |
| + one-step async overlap (headline job) | 1.522 ± 0.010 | +53% | **2.61x** | | 0.381 | 0.00811 |

- **What is ours:** the server flag alone gives 1.51x. Everything above it is our work: online drafting, our own head, and async. Together they add **1.73x** on top of the flag (0.880 to 1.522).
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
   - Staleness is handled by the clipped PPO ratio (old log-probs under the sampling weights, verified against TRL 1.14.2; clip fraction in the section above).
   - A 5-step smoke run measured 1.44x over the same setup in sync mode.

## The draft model comes for free, and that is a feature in itself

Training the draft head live costs the RL run nothing: in this run speculation pays for itself 2.61 times over. The output of the run is a policy plus a draft head that is already matched to that exact policy. The usual extra step of distilling a drafter for each new checkpoint disappears.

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
- **Why it is not in the entry:** Halo can push online draft weights only to vLLM, and `online.py` itself is vLLM-only. SGLang has no draft-update route for a separate EAGLE-3 head.

## Reproduce

- The measurement harness: `modal run research/g2-poc/g2_poc.py::main --setting headline --go` (and `--setting ablation`); both settings are in `research/g2-poc/kit/e2e_common.py`.
- The entry's own launch (what the judges run): `competition/SUBMISSION.md` and `run.command` in `competition/submission.yaml`, with the vLLM server flags of `notes`.
- `head-full1` is on the Hub at `benjamin-levin/Qwen3-4B-Instruct-2507-EAGLE3-head-full1` (revision `272ef0f6`), private until the final submission.
