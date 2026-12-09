# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none; no row covers async RL on the HuggingFace track's models, so a command of
  our own
- Best-use tracks: modal; lovable (Lovable hosts the writeup)
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: entry-async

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
interleaved launches a side: 0.5833 (base, plain server) to 1.5219 (this commit), speedup 2.609, noise margin 0.0136. The
kit's four checks pass (workload, reward, logprob gap, generation length).

- async online head-full1 vs base, plain server: 0.5833 to 1.5219

Only the headline pair is in `result.points` of the manifest (judges take the geometric mean over listed points). Ablations, superseded runs and failed runs are disclosed here and in `notes`, not listed there:

- strictly on-policy (no async) online head-full1 vs base, plain server: 0.5838 to 0.9935 (1.70x; ablation job, means)
- base commit with the drafting server (frozen public head) vs base: 0.5838 to 0.8800 (1.51x; means)
- online public head vs frozen public head: 0.8800 to 0.9172 (1.04x; means)
- async online head-full1 vs frozen public head: 0.8800 to 1.5222 (1.73x; means)
- adaptive verification (k=5) vs the same async head-full1 arm with fixed k=3: 1.767 to 1.653 samples/s/GPU, about 6.5% slower in means (kit speedup 0.940, 3 launches a side, one Modal job that Modal placed on 2x H200; `research/g2-poc/g2_poc_adaptive_result_20261208-233731.json`); not part of the submitted config
- fixed k=4 vs the same async head-full1 arm with fixed k=3: 1.755 to 1.723 samples/s/GPU, about 1.8% slower in means (3 launches a side, one Modal job placed on 2x H200; `research/g2-poc/g2_poc_k4_result_20261209-003659.json`); k=3 stays.

Reward means 0.368 (plain) and 0.381 (head) differ by less than one standard error (about 0.017). Of the async steps'
loss tokens 0.108% are clipped by the PPO ratio on average. Details: `research/g2-poc/RESULTS.md`.

**Amdahl p.** online GRPO generation (rollout) and training both happen inside every measured step, and rl_metrics.py measures steps 3..12 with server launch time excluded, so the measured step-rate speedup s applies to the whole training run: p is about 1 and the e2e gain 1/(1-p+p/s) is about s. This is our own measurement and reasoning; the organizers' per-model p is not published.

## How to reproduce

```bash
# the server and the trainer start together (different GPUs); the trainer waits for the server in its startup preflight
CUDA_VISIBLE_DEVICES=0 vllm serve ... &        # the `vllm serve` line from `notes` of the manifest
CUDA_VISIBLE_DEVICES=1 HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml torchrun --standalone \
  --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo-long12.yaml --output_dir=/tmp/halo-opt-hf-run \
  --vllm_server_timeout=900
```

A fresh vLLM 0.32.0 server on GPU 0 per launch, the trainer on GPU 1, both started at once: the trainer polls the server's
liveness route up to `--vllm_server_timeout` (900 s here, 240 s by default) before its first request or NCCL group, so it
may start first and the server's start (compile, CUDA graphs) overlaps the trainer's imports and model load. The two
`vllm serve` lines (plain for the base commit, with `--speculative-config` for ours, pinned to the revision of `head-full1`)
are in `notes` of the manifest; both carry `--cudagraph-capture-sizes 1 2 4 8 16 24 32 40 48 56 64 128 256 512`
(a launch holds 16 sequences, 64 tokens a step with 3 draft tokens), which only shortens the server's start.
About 5 minutes per launch with the server start (see the manifest's `minutes`).

## What it builds on

EAGLE-3 (head architecture and training-time-test loss), the public head taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3 (our
head is fine-tuned from it), SpecForge (chain loss adapted), vLLM 0.32 speculative decoding and its drafter update route,
TRL's GRPO trainer. Third-party data and models: Qwen3-4B-Instruct-2507, DAPO-Math-17k. Honest baseline: a frozen public
head served by vLLM on the base commit already gives 1.51x over a plain server; our addition is the online tracking, our
own head and the async overlap.

## Limits

The 2.61x includes one-step-stale rollouts, corrected by the clipped ratio; the strictly on-policy gain is 1.70x. One
model, task and GPU type; vLLM only; one trainer process; the three middle rows come from a separate job.

## Acknowledgment

- Rules read and accepted by: @benjamin-levin, 2026-12-02
