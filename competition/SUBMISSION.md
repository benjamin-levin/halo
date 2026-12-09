# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it (rev 4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none for this setup. It is a benchmark of our own: online GRPO with LoRA on GSM8K,
  2 GPUs.
- Best-use tracks: lovable (the writeup is hosted there)
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Rollouts are a large part of each GRPO step. Halo now takes the rollout draft as config (`rollout_draft_*`, checked
against the server at startup) and adds a one-step async overlap (`rollout_draft_prefetch`, in
`halo/trainers/grpo/online.py`).

How the overlap works:
- The server generates step t+1's own prompt batch with the weights of step t, while the trainer trains step t.
- Weights are pushed only at round boundaries.
- Each round is scored under the weights that sampled it. So the logprob gap still measures trainer-vs-engine numerics,
  and the clipped PPO ratio carries the one step of staleness.

For Gemma 4 26B-A4B the draft is Google's released MTP drafter (`google/gemma-4-26B-A4B-it-assistant`), served frozen,
3 tokens deep. The same shared core runs our opt-hf, opt-mistral, opt-gpt-oss and opt-meta entries.

## Result

| Pair (kit medians, steps 3 to 12, 3 interleaved launches a side) | Base | Head | Speedup | Four checks |
|---|---|---|---|---|
| MTP drafter + async vs plain (headline) | 0.6631 | 1.3417 | 2.02x (noise margin 0.104) | all pass |
| MTP drafter alone, synchronous, on-policy vs plain | 0.6542 | 0.9212 | 1.41x (noise margin 0.031) | all pass |

Units are trained samples/s/GPU over trainer and server GPUs.

Headline checks:
- reward 0.800 vs floor 0.755;
- logprob gap 0.00776 vs ceiling 0.00856;
- length 729 vs floor 684;
- workload identical.

The sync drafter-only row is an ablation and is not in `result.points` (judges take the geometric mean over listed points); it is disclosed here and in `notes`.

The drafter alone is a server flag the base commit supports. The async overlap is our change, and it adds 1.46x on top.

**Amdahl p.** online GRPO generation (rollout) and training both happen inside every measured step, and rl_metrics.py measures steps 3..12 with server launch time excluded, so the measured step-rate speedup s applies to the whole training run: p is about 1 and the e2e gain 1/(1-p+p/s) is about s. This is our own measurement and reasoning; the organizers' per-model p is not published.

## How to reproduce

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-draft-async.yaml torchrun --standalone \
  --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-grpo-lora12.yaml --output_dir=/tmp/halo-opt-gemma-run --vllm_server_timeout=900
```

- **Server:** a fresh vLLM 0.32.0 server on GPU 0 per launch. Its flags are in `notes` of the manifest. Both sides carry
  `--cudagraph-capture-sizes 1 2 4 8 16 24 32 40 48 56 64 128 256 512`, which only shortens its start.
- **Trainer:** on GPU 1, started at the same moment as the server. It polls the server's health route for up to
  `--vllm_server_timeout` (900 s).
- **Per launch:** about 3 to 7 minutes, the first one including the download.
- **The 2+2 rerun:** about 18 minutes.
- **Our measurement:** `bash research/g2-poc/gemma_hf.sh headline` and `... sync`, each one HF Jobs h200x2 job.

## What it builds on

- Google's released MTP drafter for Gemma 4 26B-A4B.
- vLLM 0.32's `gemma4_mtp` speculative proposer.
- TRL's GRPO trainer and its vLLM importance-sampling correction.
- Halo's online GRPO trainer and weight sync.
- Third-party data and models: Gemma 4 (Google), GSM8K.

## Platforms used

- **Hugging Face Jobs** (h200x2, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`): every GPU run of this track, about
  $11.5 in total (smoke, headline job, drafter-only job).
- **Lovable:** hosts the public writeup.

## Limits

- One model, one task, one GPU type, 12 steps, 3 launches a side.
- One-step drift is 0.0053 nats per token (at most 0.0078 in a step); the trainer waits 2.3 s a step for the prefetched round, so the async arm is rollout-bound; the PPO clip fraction was not logged in these HF Jobs results.
- vLLM only. LoRA with a merged full-weight push.
- The 2.02x includes one step of staleness, corrected by the clipped PPO ratio. The strictly on-policy drafter-only arm
  also passes all four checks, at 1.41x.

Writeup: https://halo-grpo-field-notes.lovable.app/

## Acknowledgment

- Rules read and accepted by: @benjamin-levin, 2026-12-02
