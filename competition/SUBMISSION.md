# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it (rev 4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none for online GRPO with speculation on this model, so this is a full-finetune
  benchmark of our own (`scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-grpo-full12.yaml`), with the
  parallelism of the shipped `gemma4-26b-a4b-code-contests-full-ep1` recipe
- Best-use tracks: modal (every run of this entry), lovable (the writeup is hosted there)
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

GRPO's rollouts are a large part of its step. Speculative decoding with Google's released MTP drafter for this model
shortens them while sampling the target's distribution exactly, and a one-step async overlap hides most of the training
behind the next rollout.

- Halo takes the rollout draft as config (`rollout_draft_*`, checked against the server at startup). Here it is the MTP
  drafter `google/gemma-4-26B-A4B-it-assistant`, served frozen 3 tokens deep.
- With `rollout_draft_prefetch` (`halo/trainers/grpo/online.py`) the server rolls round t+1 with the weights of step t
  while the trainer trains on round t. Each round is sampled whole by one policy version and scored under it, and the
  clipped PPO ratio corrects the one-step lag.
- Multi-rank: the request is launched collectively, rank 0 talks to the server, the round is broadcast, and each FSDP rank
  keeps its own shard of the behaviour weights. With prefetch on, the allocator uses expandable segments.

`HALO_ROLLOUT_DRAFT` switches it all on from a YAML file, so the base commit runs the same launch line.

## Result

Trained samples/s per GPU, 4x H200 on Modal (3 trainer ranks, EP1 + FSDP2; 1 vLLM 0.32.0 server), Gemma 4 26B-A4B full
finetune on GSM8K, lr 1e-6, 24 completions a step capped at 1024 tokens, 12 steps measured 3 to 12, seed 42, medians of
3 interleaved launches a side: 0.4765 (base, plain server) to 0.8462 (this commit), speedup 1.776, noise margin 0.048.
The kit's four checks pass (workload; reward 0.833 against a floor of 0.821; logprob gap 0.00754 against a ceiling of
0.00834; generation length 647 against a floor of 530).

- MTP drafter + one-step async vs base, plain server: 0.4765 to 0.8462 (medians; means 0.476 to 0.843)

Only the headline pair is in `result.points` of the manifest. Not listed there:

- rollout ms per decode step: 8.71 to 2.57 (3.38x, means); trained tokens/s/GPU 2.02x
- smoke (6 steps, one launch an arm): peak reserved memory 101 GiB of 141 per trainer GPU, 0 allocator retries
- superseded: our LoRA benchmark on 2 GPUs (2.02x), replaced because this model has a full config

Raw data: `research/g2-poc/g2_poc_gemma_fullheadline_result_20261212-043300.json` and the smoke result beside it.

**Amdahl p.** online GRPO generation (rollout) and training both happen inside every measured step, and rl_metrics.py measures steps 3..12 with server launch time excluded, so the measured step-rate speedup s applies to the whole training run: p is about 1 and the e2e gain 1/(1-p+p/s) is about s. This is our own measurement and reasoning; the organizers' per-model p is not published.

## How to reproduce

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-draft-async.yaml CUDA_VISIBLE_DEVICES=1,2,3 \
  torchrun --standalone --nproc_per_node=3 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-grpo-full12.yaml --output_dir=/tmp/halo-opt-gemma-run \
  --vllm_server_timeout=900
```

A fresh vLLM 0.32.0 server on GPU 0 per launch (flags in `notes` of the manifest; the head side adds
`--speculative-config` with the MTP drafter pinned to its revision), started at the same moment as the trainer: the
trainer polls the server's liveness route up to `--vllm_server_timeout` before its first request. About 4 to 6 minutes
per launch. The base side runs the same command on the base commit. The whole measurement is one Modal job:
`G2_TARGET=gemma research/g2-poc/g2_poc.py --setting gemma_fullheadline`.

## What it builds on

Google's released MTP drafter `google/gemma-4-26B-A4B-it-assistant` (served frozen), vLLM 0.32's gemma4_mtp proposer,
TRL's GRPO trainer and its vLLM importance-sampling correction, PyTorch FSDP2, Halo's online GRPO trainer and weight sync.
Third-party data and models: Gemma 4 26B-A4B (Google), GSM8K.

## Platforms used

Modal (4x H200, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`): every full-finetune run of this entry, about $15 (smoke
and headline). Hugging Face Jobs (not a partner track) ran our earlier LoRA benchmark. Lovable hosts the public writeup.

## Limits

- The drafter is served frozen, so the speculation itself is a server flag the base commit supports. Our part is the
  async overlap, its multi-rank version and the config-checked draft wiring.
- The async rounds are one policy step stale, corrected by the clipped ratio; one-step drift averages 0.007 nats per
  token per launch.
- The reward check passes with a small margin: 0.833 against a floor of 0.821. Plain launches scored 0.85 to 0.88 and
  ours 0.81 to 0.83 over 12 steps.
- One model, task and GPU type; vLLM only; one node. The trainer still waits about 2.5 s a step for the prefetched round.

## Acknowledgment

- Rules read and accepted by: @benjamin-levin, 2026-12-02
