# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none. The opt-mistral rows cover Mistral Small 4 only, so this is a full-finetune
  command of our own
- Best-use tracks: modal; lovable (Lovable hosts the writeup)
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: opt-ministral

## What changed and why

Rollouts dominate an online GRPO step. A public EAGLE-3 head of Ministral 3 8B cuts them while it samples the policy's
distribution exactly, and the head trains online on the policy's hidden states.

One-step async (`rollout_draft_prefetch` in `halo/trainers/grpo/online.py`) hides training behind the next rollout, but
on this task always-async cost too much reward (see below). So we added `rollout_draft_async_ratio`: the share of round
boundaries requested early. 1.0 is always async, 0 is strictly on-policy. At 0.25 every 4th round is prefetched and the
rest are on-policy. On-policy rounds skip the behaviour-weight swap, so their drift is exactly 0.

Two small core fixes make the online head work on this family:

- `halo/models/draft/online_term.py` arms the capture on the multimodal composite, which embeds the ids itself.
- `halo/models/draft/eagle3_head.py` builds the draft layer's YaRN table the way transformers builds the tower's.

`scripts/benchmarks/rollout_draft/convert_economize_eagle3.py` renames the public economize head to vLLM's layout and
leaves the values unchanged. `HALO_ROLLOUT_DRAFT` switches all of it on, so the base commit runs the same launch line.

## Result

Setup:

- 2x H200 on Hugging Face Jobs: one trainer, one vLLM 0.32.0 server.
- Ministral-3-8B-Instruct-2512 online GRPO, full finetune (lr 1e-6), on DAPO-Math-17k
  (`scripts/benchmarks/rollout_draft/configs/ministral3-8b-online-grpo-full12.yaml`).
- 16 completions a step, up to 2048 tokens, 12 steps, measured over steps 3 to 12, seed 42.
- Medians of 3 interleaved launches a side.

Trained samples/s per GPU went from 0.4298 (base, plain server) to 0.6678 (this commit, async ratio 0.25): speedup
1.554. All four checks pass: workload, reward (0.2125 against a floor of 0.200), logprob gap (0.00533 against a ceiling
of 0.00604) and generation length (1884 against a floor of 1633).

- Online draft + async ratio 0.25 vs base, plain server (medians): 0.4298 to 0.6678.

Only the headline pair is in `result.points` of the manifest. The other two settings, same config and platform, one job
each, are disclosed here and in `notes`:

| Async ratio | Speedup | Reward vs floor | Checks |
|---|---|---|---|
| 0 (on-policy online draft) | 1.406 | 0.206 vs 0.200 | pass |
| **0.25 (this entry)** | **1.554** | **0.2125 vs 0.200** | **pass** |
| 1.0 (always async) | 2.334 | 0.169 vs 0.1875 | reward fails |

Superseded: our LoRA benchmark (2.387x, `research/g2-poc/results/ministral-headline-v2/`), replaced because full
finetuning is the main row where a full config exists.

**Amdahl p.** online GRPO generation (rollout) and training both happen inside every measured step, and rl_metrics.py measures steps 3..12 with server launch time excluded, so the measured step-rate speedup s applies to the whole training run: p is about 1 and the e2e gain 1/(1-p+p/s) is about s. This is our own measurement and reasoning; the organizers' per-model p is not published.

## How to reproduce

```bash
test ! -f scripts/benchmarks/rollout_draft/convert_economize_eagle3.py || test -f /tmp/halo-heads/econ-ministral8b/model.safetensors \
  || python scripts/benchmarks/rollout_draft/convert_economize_eagle3.py /tmp/halo-heads/econ-ministral8b; \
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/ministral3-8b-draft-econ-online-r25.yaml torchrun \
  --standalone --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/ministral3-8b-online-grpo-full12.yaml --output_dir=/tmp/halo-opt-mistral-run --vllm_server_timeout=900
```

The run needs 2 H200s:

- A fresh vLLM 0.32.0 server on one GPU per launch. Its flags are in `notes` of the manifest, and the head side adds the
  `--speculative-config` named there.
- The trainer on the other GPU, started at the same moment as the server: it polls the server's liveness route up to
  `--vllm_server_timeout` before its first request. On the head side run the converter line first (seconds).

A launch takes about 5 minutes on the base side and 4 on ours, server start included. The whole measurement is one HF
Jobs job: `bash research/g2-poc/hf_jobs.sh ministral fullratio`.

## What it builds on

Nothing of other participants. Published work reused:

- EAGLE-3, for the head architecture and the training-time-test chain loss.
- The public head `flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512` (apache-2.0), renamed only.
- vLLM 0.32 speculative decoding and its drafter update route.
- Our own opt-hf entry: the online head and `rollout_draft_prefetch`.

Third-party data and models: Ministral-3-8B-Instruct-2512 and DAPO-Math-17k.

## Limits

- The ratio was picked from three settings on this one task, each a single job. Other tasks may need another value.
- With the fixed seed the three launches a side are close copies, so the noise band is narrow.
- In steps 3 to 12, 2 of 10 steps are async; their rounds are one policy step stale, corrected by the clipped PPO ratio.
- vLLM only. One model, task and GPU type.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @benjamin-levin, 2026-12-02
