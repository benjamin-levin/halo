# opt-gemma smoke: Gemma 4 26B-A4B-it, LoRA, frozen Google MTP drafter + one-step async (2026-12-07)

Smoke only (no headline, no ablation). HF job `6b16f9ccd4e4160c761b8557`, h200x2, 13.1 min wall (18:24:18 to 18:37:22 UTC), about $2.2 at $10/h (hard timeout was 30 min = $5).

Setup: `google/gemma-4-26B-A4B-it` rev `4d7ae498`, LoRA r16 on q/k/v/o (language model only; Halo excludes the vision tower's clippable linears), merged full-weight NCCL push (`use_peft`, no adapter sync), sdpa (mem-efficient, `sdpa_flex_sliding`), `use_chunked_grpo_logprobs`, pinned `gemma4-reasoning-effort.jinja` (trainer and server), GSM8K, 16 completions a step (4 prompts x 4), up to 1024 tokens, lr 1e-5, 4 steps, measured over steps 3 and 4. GPU 0 vLLM 0.32.0, GPU 1 trainer. One config file for both arms (`scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-grpo-lora12.yaml`), parsed unchanged by the base commit `db5cca3f`.

## Draft choice

Google released `google/gemma-4-26B-A4B-it-assistant` (rev `6e5aaaf4`, `Gemma4AssistantForCausalLM`, 0.42B, MTP drafter conditioned on the target's hidden states and sharing its KV). vLLM 0.32.0 serves it (`gemma4_mtp` proposer; the server log shows the draft layers bound to target layers 28 and 29). It is frozen (`rollout_draft_method: mtp`, `rollout_draft_model` = the assistant, 3 tokens deep, `rollout_draft_online` false) plus `rollout_draft_prefetch: true`. No offline head training, no `DraftForwardTerm`, so the inputs_embeds guard is not on this path.

## Per arm (n = 1 launch each, window = steps 3 and 4)

| | plain (base commit, plain server) | mtp + async (head) |
|---|--:|--:|
| samples/s/GPU | 0.635 | 1.172 (1.85x) |
| step time, steps 3-4 | 12.5 s | 6.6 to 7.1 s |
| rollout per step | 8.9 s (blocking) | 5.5 to 6.0 s (hidden behind training; trainer waited 0 to 3.3 s) |
| ms per decode step (rl_metrics) | 8.67 | 3.06 (2.83x) |
| train side per step (micro steps 1.3 s x 1, loss fwd 0.67 s, sync 1.0 s) | ~3.7 s | ~3.7 s |
| draft acceptance length | | 3.31, 3.45, 3.41, 3.48 per policy version (of max 4); per position 0.87-0.90 / 0.77-0.83 / 0.68-0.76 |
| logprob gap (window mean) | 0.00856 | 0.00902 |
| logprob gap per step | 0.0111 0.0125 0.0079 0.0092 | 0.0109 0.0109 0.0088 0.0093 |
| reward (window) | 0.656 | 0.750 |
| completion length (window) | 789, clipped 34% | 772, clipped 25% |
| server ready / trainer / launch wall | 190 s / 109 s / 301 s | 260 s / 125 s / 387 s |
| parity probe | 0.003 nats | 0.003 nats |
| trainable params / param memory | 11.5M (0.04%) / 48.1 GB | same |

Peak memory was not logged (no OOM on 141 GB; 48 GB of bf16 weights plus the LoRA behavior copy). Policy push took ~1.0 s a step, drift max 0.42 nats at step 4 of the async arm (one-step stale policy, as designed).

## Logprob gap

Gemma's gap is small, not the several nats the docs warn about: that noise is on low-probability tokens, and the check reads the mean over sampled tokens (0.009, against gpt-oss's 0.020). Plain and head agree to within the step noise (all-4-steps means 0.0102 plain, 0.0099 head), as expected, since speculative verification is scored by the target (`processed_logprobs`) and the trainer side is identical. The judge's ceiling is the highest base window mean plus max(10% of the base median, the spread of the base repeats), about 0.001 plus spread; per-step spread on plain is 0.002 (sd), a ten-step window mean should be about 0.0007, so the ceiling sits around 0.002 above the base. I expect the check to pass, with n = 1 and a 2-step window as the caveat. The importance-ratio mean (0.45 to 0.94) and min (0.0) are noisy in both arms.

## Reward and length

Four prompts a step is a small sample (reward 0.25 to 0.75 per step in both arms); the prompts per step are the same across launches (data_seed 42). Thinking is on (effort low) so completions average ~780 tokens and 25 to 35% hit the 1024 cap. Losses and grad norms are exactly 0 on some steps (all-equal groups). The reward band is max(0.02, base spread), so the reward check carries the most risk of the four, from sampling noise alone.

## Projected judges' rerun (2 plain + 2 head, 12 steps)

Per launch at 12 steps: plain about 190 + 109 + 8 x 12.5 = 400 s, head about 260 + 125 + 8 x 7 = 440 s (the second head launch should boot faster once the compile cache is warm). Two of each: 27 to 29 minutes plus the cold 52 GB download (about 1 min here) is at the 30-minute limit. At max_steps 8 it is about 24 to 25 minutes. The head launch's server boot (260 s) is the largest single cost.

## Cost

| Job | Purpose | Duration | Cost |
|---|---|--:|--:|
| `6b16f9ccd4e4160c761b8557` | smoke, 4 steps, mtp+async arm and plain arm | 13.1 min | $2.2 |

## Reproduce

`bash research/g2-poc/gemma_hf.sh smoke` (`DRY=1` stops after the CPU gates); `python3 research/g2-poc/hfjob_collect.py gemma smoke <job id>`. CPU checks: `results/gemma-smoke/cpu_checks.log`. Raw data: `results/gemma-smoke/{result.json,job.log}`.
