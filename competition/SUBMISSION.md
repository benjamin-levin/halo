# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16 (the BF16 mirror of openai/gpt-oss-20b, rev cc89b3e7fd423253264883a80a4fa5abc619649f)
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none for this setup. The official row gpt-oss-20b-online-grpo-ep2 (3 GPUs, EP2
  trainer) is the model for the recipe (GSM8K, 256-token prompts, 1024-token completions); this benchmark of our own runs
  on 2 GPUs with a LoRA trainer.
- Best-use tracks: lovable (the writeup is hosted there)
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

GRPO's rollouts are a large part of its step. Speculative decoding with an EAGLE-3 head shortens them while sampling the
target's distribution exactly. Halo now takes the rollout draft as config (`rollout_draft_*`, checked against the server
at startup) and trains an online EAGLE-3 head (`halo/models/draft/`, `halo/trainers/grpo/rollout/draft_sync.py`) on the
hidden states its loss forward computes, while the servers generate, pushing it into vLLM's drafter every 2nd policy push.
With `rollout_draft_prefetch` (`halo/trainers/grpo/online.py`) the server rolls round t+1 with the weights of step t while
the trainer trains on round t; each round is sampled whole by one policy version and scored under it, and the clipped PPO
ratio corrects the one-step lag. For gpt-oss-20b the policy is a LoRA adapter, sent to the server as a merged full-weight
push (adapter sync refuses speculative decoding); the live attention sinks are carried by flex_attention on Hopper and the
harmony chat template is pinned so training and serving render the same prompt. The head is the public
zhuyksir/EAGLE3-gpt-oss-20b-bf16, started as released and trained online. `HALO_ROLLOUT_DRAFT` switches it on from a YAML
file, so the base commit runs the same launch line.

## Result

Trained samples/s per GPU, 2x H200 on Hugging Face Jobs (1 trainer, 1 vLLM 0.32.0 server), gpt-oss-20b LoRA online GRPO
on GSM8K, 16 completions a step capped at 1024 tokens, lr 1e-5, 12 steps measured 3 to 12, seed 42, medians of 4
interleaved launches a side: 0.8845 (base, plain server) to 1.5203 (this commit), speedup 1.719, noise margin 0.101. The
kit's four checks pass (workload, reward 0.894 against a floor of 0.838, logprob gap 0.01953 against a ceiling of 0.02195,
generation length 306 against a floor of 284).

- async online public head vs base, plain server: 0.8845 to 1.5203 (medians; means 0.873 to 1.516)

Only the headline pair is in `result.points` of the manifest (judges take the geometric mean over listed points). Ablations, superseded runs and failed runs are disclosed here and in `notes`, not listed there:

- base commit with the drafting server (frozen public head) vs base, plain server: 0.873 to 0.984 (1.13x, means; two jobs)
- online public head without async vs frozen public head: 0.984 to 0.979 (no gain, inside noise)
- async vs the same online head without async: 0.979 to 1.659 (1.77x in the kit's judge, means)
- async online public head vs frozen public head: 0.984 to 1.659 (ablation job, means)
- superseded first headline, before the shared prefetch fix (`research/g2-poc/results/gptoss-headline-prefix/`, medians): 0.8837 to 1.4391 (1.628x); its reward check failed narrowly (head 0.8469 against a floor of 0.8488)

Details and raw data: `research/g2-poc/RESULTS-gptoss.md`, `research/g2-poc/results/gptoss-*/`.

**Amdahl p.** online GRPO generation (rollout) and training both happen inside every measured step, and rl_metrics.py measures steps 3..12 with server launch time excluded, so the measured step-rate speedup s applies to the whole training run: p is about 1 and the e2e gain 1/(1-p+p/s) is about s. This is our own measurement and reasoning; the organizers' per-model p is not published.

## How to reproduce

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-draft-async.yaml torchrun --standalone \
  --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-grpo-lora12.yaml --output_dir=/tmp/halo-opt-gptoss-run --vllm_server_timeout=900
```

A fresh vLLM 0.32.0 server on GPU 0 per launch (flags in `notes` of the manifest; both sides carry
`--cudagraph-capture-sizes 1 2 4 8 16 24 32 40 48 56 64 128 256 512`, which only shortens its start), the trainer on
GPU 1, started at the same moment as the server: it polls the server's liveness route up to `--vllm_server_timeout` (900 s
here, 240 s by default) before its first request or NCCL group, so the server's start overlaps the trainer's imports and
model load. About 4 to 6 minutes per launch with the server start. The whole measurement runs as one HF Jobs h200x2 job:
`bash research/g2-poc/gptoss_hf.sh headline`.

## What it builds on

EAGLE-3 (head architecture and training-time-test loss), the public head zhuyksir/EAGLE3-gpt-oss-20b-bf16, SpecForge
(chain loss adapted), vLLM 0.32 speculative decoding and its drafter update route, TRL's GRPO trainer. Third-party data
and models: gpt-oss-20b (OpenAI, via the unsloth BF16 mirror), GSM8K. Honest baseline: a frozen public head served by vLLM
on the base commit already gives 1.13x over a plain server; the rest of the gain is the async overlap, and online training
of the head added nothing measurable in 12 steps.

## Platforms used

Hugging Face Jobs (h200x2, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`): every GPU run of this track, about $24 in
total, including a smoke, a headline run before a shared prefetch fix and the final headline and ablation. No partner
platform besides Lovable, which hosts the public writeup.

## Limits

The speedup is almost all the async overlap, and its rounds are one policy step stale (corrected by the clipped ratio).
LoRA on the attention projections only; a merged full-weight push each step. One model, task and GPU type; vLLM only; one
trainer process. The headline and the ablation are separate jobs, and the async arm ran 1.52 in one and 1.66 in the other. One-step drift is 0.0155 nats per token (at most 0.0217 in a step); the trainer waits 0.29 s a step for the prefetched round, so the async arm is trainer-bound; the PPO clip fraction was not logged in these HF Jobs results.

## Acknowledgment

- Rules read and accepted by: @benjamin-levin, 2026-12-02
