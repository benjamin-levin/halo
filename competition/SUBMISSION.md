# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none; no row covers async RL on the HuggingFace track's models, so a command of
  our own
- Best-use tracks: modal
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

GRPO's rollouts dominate its step, and speculative decoding with an EAGLE-3 head cuts them while sampling the
target's distribution exactly. A released head decays as the policy moves. Halo now takes the rollout draft as config
(`rollout_draft_*` in `halo/configs/grpo.py`, checked against the server at startup in `engine_preflight.py`) and
trains an online EAGLE-3 head (`halo/models/draft/`, `halo/trainers/grpo/rollout/draft_sync.py`) on the hidden states
its own loss forward computes, queued on the trainer GPU while it waits on rollouts, and pushed into vLLM's drafter
after every policy push over the same NCCL group. `HALO_ROLLOUT_DRAFT` (`halo/configs/parser.py`) switches it on from a
YAML file, so the base commit runs the same launch line.

## Result

Trained samples/s per GPU, 2x H100 (1 trainer, 1 vLLM 0.32.0 server), Qwen3-4B-Instruct-2507 online GRPO on GSM8K,
16 completions a step capped at 384 tokens, lr 1e-6, steps 3 to 20, seed 42, medians of 3 launches a side:
3.1421 (base, plain server) to 4.0203 (online head). The kit's judge reads speedup 1.280 with noise margin 0.097;
its reward check fails (head median 0.858 below the base floor 0.865).

- online head vs base, plain server: 3.1421 to 4.0203
- base commit with the drafting server (frozen public head) vs base, plain server: 3.1421 to 4.4645
- online head vs base commit with the drafting server: 4.4645 to 4.0203 (a slowdown)
- rollout ms per decode step, base plain vs online head: 4.7800 to 2.8639
- rollout ms per decode step, frozen head vs online head: 2.5494 to 2.8639 (a slowdown)

## How to reproduce

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml torchrun --standalone \
  --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo.yaml --output_dir=<empty dir>
```

2 H100s: a fresh vLLM 0.32.0 server on one per launch (its flags are in `notes` of the manifest; the head side adds the
`--speculative-config` named there), the trainer on the other. About 5 minutes per launch with the server start.

## What it builds on

Nothing of other participants. Published work reused: EAGLE-3 (head architecture and training-time-test chain loss),
the public head taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3 (our heads are fine-tuned from it), SpecForge (chain loss
adapted), vLLM 0.32 speculative decoding and its drafter update route. Third-party data and models: Qwen3-4B-Instruct-2507,
GSM8K. Honest baseline: a frozen public head served by vLLM on the base commit already gives 1.42x over a plain server
(4.4645 vs 3.1421); our addition is the online tracking, the off-critical-path training and a better head. The result
above predates the worker-thread launch fix and is being re-measured (see `notes`); the writeup is
`research/g2-poc/WRITEUP.md`.

## Limits

On this workload a frozen public head served by vLLM, which the base commit already runs, is faster than the online
head; the online head reaches higher acceptance but costs time in its rollout and sync phases. vLLM only; no TP, CP or
PP trainer for the online head; one model, task and GPU type.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @benjamin-levin, 2026-12-02
