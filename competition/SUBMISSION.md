# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none; no row covers async RL on the HuggingFace track's models, so a command of
  our own
- Best-use tracks: modal
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: <!-- fill with the pushed branch name -->

## What changed and why

GRPO's rollouts dominate its step. Speculative decoding with an EAGLE-3 head shortens them while sampling the target's
distribution exactly, and a released head decays as the policy moves. Halo now takes the rollout draft as config
(`rollout_draft_*`, checked against the server at startup) and trains an online EAGLE-3 head
(`halo/models/draft/`, `halo/trainers/grpo/rollout/draft_sync.py`) on the hidden states its loss forward computes, while
the servers generate, pushing it into vLLM's drafter every 4th policy push. With `rollout_draft_prefetch`
(`halo/trainers/grpo/online.py`) the servers roll round t+1 with the weights of step t while the trainer trains on round t;
each round is sampled whole by one policy version and scored under it, and the clipped PPO ratio corrects the one-step lag.
The head, `head-full1`, is our own, trained on this task. `HALO_ROLLOUT_DRAFT` switches it all on from a YAML file, so the
base commit runs the same launch line.

## Result

Trained samples/s per GPU, 2x H100 on Modal (1 trainer, 1 vLLM 0.32.0 server), Qwen3-4B-Instruct-2507 online GRPO on
DAPO-Math-17k (en), 16 completions a step capped at 2048 tokens, lr 1e-6, 12 steps measured 3 to 12, seed 42, medians of 5
interleaved launches a side: 0.5785 (base, plain server) to 1.4966 (this commit), speedup 2.587, noise margin 0.0112. The
kit's four checks pass (workload, reward, logprob gap, generation length).

- async online head-full1 vs base, plain server: 0.5785 to 1.4966
- strictly on-policy (no async) online head-full1 vs base, plain server: 0.5782 to 0.9935 (1.72x; ablation job, means)
- base commit with the drafting server (frozen public head) vs base: 0.5782 to 0.8800 (means)
- online public head vs frozen public head: 0.8800 to 0.9172 (means)
- async online head-full1 vs frozen public head: 0.8800 to 1.4980 (means)

Reward means 0.374 (plain) and 0.361 (head) differ by less than one standard error (about 0.017). Of the async steps'
loss tokens 0.115% are clipped by the PPO ratio on average. Details: `research/g2-poc/RESULTS.md`.

## How to reproduce

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml torchrun --standalone \
  --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo-long12.yaml --output_dir=/tmp/halo-opt-hf-run
```

A fresh vLLM 0.32.0 server on GPU 0 per launch, the trainer on GPU 1. The two `vllm serve` lines (plain for the base
commit, with `--speculative-config` for ours, pinned to the revision of `head-full1`) are in `notes` of the manifest.
About 5 minutes per launch with the server start.

## What it builds on

EAGLE-3 (head architecture and training-time-test loss), the public head taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3 (our
head is fine-tuned from it), SpecForge (chain loss adapted), vLLM 0.32 speculative decoding and its drafter update route,
TRL's GRPO trainer. Third-party data and models: Qwen3-4B-Instruct-2507, DAPO-Math-17k. Honest baseline: a frozen public
head served by vLLM on the base commit already gives 1.52x over a plain server; our addition is the online tracking, our
own head and the async overlap.

## Limits

The 2.59x includes one-step-stale rollouts, corrected by the clipped ratio; the strictly on-policy gain is 1.72x. One
model, task and GPU type; vLLM only; one trainer process; the three middle rows come from a separate job.

## Acknowledgment

- Rules read and accepted by: @benjamin-levin, 2026-12-02
