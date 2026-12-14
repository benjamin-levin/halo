# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B (rev 1297fd7dfeac4598948a5d15886968435c81c2b7), draft meta-models/Muse-Glimmer-30B-assistant (rev c676cce91658f9568aaf264a416211e2782735b7)
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none for this setup. The weight-sync row muse-glimmer-30b-weight-sync-fsdp2 (3 B300s, no draft) and Halo's examples/grpo/online/muse_glimmer recipe are the model for it; this benchmark of our own runs on 2 GPUs with a LoRA trainer.
- Best-use tracks: lovable (the writeup is hosted there)
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

GRPO's rollouts are a large part of its step. Speculative decoding shortens them while sampling the target's distribution exactly. Halo takes the rollout draft as config (`rollout_draft_*`, checked against the server at startup). For Muse Glimmer 30B the draft is the release's own DFlash drafter, served 15 tokens deep and frozen; its shared embedding and head follow the policy push. With `rollout_draft_prefetch` (`halo/trainers/grpo/online.py`) the server rolls round t+1 with the weights of step t while the trainer trains on round t; each round is sampled whole by one policy version and scored under it, and the clipped PPO ratio corrects the one-step lag. The policy is a LoRA adapter, sent to the server as a merged full-weight push. `HALO_ROLLOUT_DRAFT` switches the draft on from a YAML file, so the base commit runs the same launch line.

## Result

Trained samples/s per GPU, 2x H200 on Hugging Face Jobs (1 trainer, 1 vLLM 0.32.0 server), Muse Glimmer 30B LoRA online GRPO on GSM8K, 24 completions a step (6 prompts x 4) capped at 1024 tokens, lr 1e-5, 10 steps measured 3 to 10, seed 42, medians of 3 interleaved launches a side: 0.3729 (base, plain server) to 0.7349 (this commit), speedup 1.971, noise margin 0.040. All four kit checks pass: workload, reward (0.755 against a floor of 0.677), logprob gap (0.01073 against a ceiling of 0.01212), generation length (506.5 against a floor of 467.1).


Only the headline pair is in `result.points` of the manifest (judges take the geometric mean over listed points). Ablations, superseded runs and failed runs are disclosed here and in `notes`, not listed there:

The drafter alone, synchronous and strictly on-policy (second job, same config): 0.3682 to 0.5110, 1.39x, all four checks pass. So the async overlap adds 1.44x on top of the drafter. This is an ablation and is not in `result.points`.

An earlier run at 16 completions a step and 8 steps gave 2.51x but failed the reward check by 0.011 (head median 0.708 against a floor of 0.719). With launches sharing a seed, the reward band is narrower than sampling noise at 96 measured samples. We doubled the measured samples to 192 and reran; both runs are in the artifacts.

- superseded earlier run, async frozen DFlash vs base, plain server: 0.3075 to 0.7710 (medians)
- superseded earlier ablation job (means): drafting server only (no async) vs plain: 0.306 to 0.493 (1.61x)
- superseded earlier ablation job (means): async only on a plain server vs plain: 0.306 to 0.484 (1.58x)
- superseded earlier ablation job (means; 2 launches): async + drafter vs drafter alone: 0.493 to 0.749 (1.52x)

Details and raw data: `research/g2-poc/RESULTS-glimmer.md`, `research/g2-poc/results/glimmer-*/`.

**Amdahl p.** online GRPO generation (rollout) and training both happen inside every measured step, and rl_metrics.py measures steps 3..10 with server launch time excluded, so the measured step-rate speedup s applies to the whole training run: p is about 1 and the e2e gain 1/(1-p+p/s) is about s. This is our own measurement and reasoning; the organizers' per-model p is not published.

## How to reproduce

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/glimmer-30b-draft-async.yaml torchrun --standalone \
  --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/glimmer-30b-online-grpo-lora10.yaml --output_dir=/tmp/halo-opt-meta-run --vllm_server_timeout=900
```

A fresh vLLM 0.32.0 server on GPU 0 per launch (flags in `notes` of the manifest; both sides carry `--cudagraph-capture-sizes 1 2 4 8 16 32 48 64 80 96 112 128 144 160 176 192 208 224 240 256 272 288 304 320 336 352 368 384 400 416 432 448 464 480 496 512`, which only shortens its start), the trainer on GPU 1, started at the same moment as the server: it polls the server's liveness route up to `--vllm_server_timeout` (900 s here, 240 s by default) before its first request or NCCL group, so the server's start overlaps the trainer's imports and model load. About 4.5 to 6 minutes per drafting + async launch and 7 to 8.5 per plain launch. Our measurement runs as two HF Jobs h200x2 jobs: `bash research/g2-poc/glimmer_hf.sh headline2` and `bash research/g2-poc/glimmer_hf.sh sync`.

## What it builds on

The DFlash drafter released with Muse Glimmer, vLLM 0.32's dflash speculative method, TRL's GRPO trainer. Third-party data and models: meta-models/Muse-Glimmer-30B and its assistant (Apache-2.0), GSM8K.

## Platforms used

Hugging Face Jobs (h200x2, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`): every run of the scored LoRA entry, about $28 in total (a smoke, the first headline and ablation, and the rerun's two jobs). The unscored full-finetune attempts (none passed; see the writeup) ran on HF Jobs h200x8 and, for one workload, on Modal 8x H200. Lovable hosts the public writeup.

## Limits

The first run's reward check failed narrowly at 96 measured samples; the rerun at 192 passes every check. Nothing trains the drafter. Rounds are one policy step stale (clipped PPO ratio; one-step drift 0.0074 nats per token, at most 0.0081 in a step; the trainer never waits for the prefetched round, so the async arm is trainer-bound; the PPO clip fraction was not logged in these HF Jobs results). LoRA only; merged full-weight push each step; 10 steps; one model, task and GPU type; vLLM only; one trainer process. The judges' 2+2 rerun is about 26 minutes.

## Acknowledgment

- Rules read and accepted by: @benjamin-levin, 2026-12-02
