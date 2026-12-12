# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16 (the BF16 mirror of openai/gpt-oss-20b, rev cc89b3e7fd423253264883a80a4fa5abc619649f)
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): gpt-oss-20b-online-grpo-ep2, full finetune, run with its official config
  (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`) unchanged on both sides, plus
  `--attn_implementation=flex_attention`
- Best-use tracks: modal (every run of this entry), lovable (the writeup is hosted there)
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

GRPO's rollouts are a large part of its step. Speculative decoding with an EAGLE-3 head shortens them while sampling the
target's distribution exactly, and a one-step async overlap hides most of what is left behind the optimizer step.

- Halo takes the rollout draft as config (`rollout_draft_*`, checked against the server at startup) and trains an online
  EAGLE-3 head (`halo/models/draft/`, `halo/trainers/grpo/rollout/draft_sync.py`) on the hidden states its loss forward
  already computes, pushing it into vLLM's drafter every 2nd policy push. The head is the public
  zhuyksir/EAGLE3-gpt-oss-20b-bf16, started as released.
- With `rollout_draft_prefetch` (`halo/trainers/grpo/online.py`) the server rolls round t+1 with the weights of step t
  while the trainer trains on round t. Each round is sampled whole by one policy version and scored under it, and the
  clipped PPO ratio corrects the one-step lag.
- Multi-rank: the request is launched collectively, rank 0 talks to the server, the round is broadcast, and each FSDP rank
  keeps its own shard of the behaviour weights, swapped in after resharding.
- With prefetch on, `scripts/training/grpo/online.py` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (unless
  already set). Without it the async arm stalled 20 s on step 3 while the caching allocator grew its pool for a new peak
  shape (0 allocation retries, so not memory pressure).

`HALO_ROLLOUT_DRAFT` switches it all on from a YAML file, so the base commit runs the official config with the same
launch line.

## Result

Trained samples/s per GPU, 3x H200 on Modal (2 trainer ranks with EP2, 1 vLLM 0.32.0 server), the official
gpt-oss-20b-online-grpo-ep2 config: full finetune, GSM8K, 8 completions a step capped at 1024 tokens, lr 1e-6, 20 steps
measured 3 to 20, seed 42, medians of 3 interleaved launches a side: 0.3983 (base, plain server) to 0.6704 (this commit),
speedup 1.683. The kit's four checks pass (workload; reward 0.854 against a floor of 0.8125; logprob gap 0.0182 against a
ceiling of 0.0211; generation length 390).

- async online public head vs base, plain server: 0.3983 to 0.6704 (medians; means 0.386 to 0.690)

Only the headline pair is in `result.points` of the manifest. Not listed there:

- rollout ms per decode step: 5.50 to 1.62 (3.39x, means); trained tokens/s/GPU 1.68x
- allocator smoke (8 steps, one launch an arm): mean step 3 to 8 of 9.1 s plain, 3.8 s async with expandable segments;
  a worst-shape warm-up and a CPU offload of the behaviour copy were tested and dropped (no gain; offload cost 0.4 s a step)
- superseded: our earlier LoRA benchmark on 2 GPUs (1.72x, `research/g2-poc/results/gptoss-headline/`), replaced because
  this model has a full-finetune reference row

Raw data: `research/g2-poc/g2_poc_gptoss_fullheadline_result_20261211-234757.json` and the two smoke results beside it.

**Amdahl p.** online GRPO generation (rollout) and training both happen inside every measured step, and rl_metrics.py measures steps 3..20 with server launch time excluded, so the measured step-rate speedup s applies to the whole training run: p is about 1 and the e2e gain 1/(1-p+p/s) is about s. This is our own measurement and reasoning; the organizers' per-model p is not published.

## How to reproduce

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/gptoss-20b-online-draft-async.yaml CUDA_VISIBLE_DEVICES=1,2 \
  torchrun --standalone --nproc_per_node=2 scripts/training/grpo/online.py \
  scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=/tmp/halo-opt-gptoss-run \
  --vllm_server_timeout=900 --attn_implementation=flex_attention
```

A fresh vLLM 0.32.0 server on GPU 0 per launch (flags in `notes` of the manifest; the head side adds
`--speculative-config` with the public head pinned to its revision), started at the same moment as the trainer: the
trainer polls the server's liveness route up to `--vllm_server_timeout` before its first request. About 4 to 6 minutes
per launch. The base side runs the same command on the base commit. The whole measurement is one Modal job:
`research/g2-poc/g2_poc.py --setting gptoss_fullheadline`.

## What it builds on

EAGLE-3 (head architecture and training-time-test loss), the public head zhuyksir/EAGLE3-gpt-oss-20b-bf16, SpecForge
(chain loss adapted), vLLM 0.32 speculative decoding and its drafter update route, TRL's GRPO trainer, PyTorch FSDP2.
Third-party data and models: gpt-oss-20b (OpenAI, via the unsloth BF16 mirror), GSM8K.

## Platforms used

Modal (3x H200, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`): every full-finetune run of this entry, about $15 (two
smokes and the headline). Hugging Face Jobs (not a partner track) ran our earlier LoRA benchmark. Lovable hosts the
public writeup.

## Limits

- Most of the gain is the async overlap, and its rounds are one policy step stale (corrected by the clipped ratio).
  One-step drift averages 0.017 to 0.018 nats per token per launch, at most 0.054 in a step.
- On GSM8K at lr 1e-6 most groups are all-correct, so only 2 to 8 of the 20 steps of a launch carry a nonzero gradient,
  on both sides. The reward check passes, but 20 steps is a short run.
- One model, task and GPU type; vLLM only; one node. The trainer still waits 0.5 to 1.4 s a step for the prefetched
  round.

## Acknowledgment

- Rules read and accepted by: @benjamin-levin, 2026-12-02
