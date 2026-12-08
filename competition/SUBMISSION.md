# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B (rev 1297fd7dfeac4598948a5d15886968435c81c2b7), draft meta-models/Muse-Glimmer-30B-assistant (rev c676cce91658f9568aaf264a416211e2782735b7)
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none for this setup. The weight-sync row muse-glimmer-30b-weight-sync-fsdp2 (3 B300s, no draft) and Halo's examples/grpo/online/muse_glimmer recipe are the model for it; this benchmark of our own runs on 2 GPUs with a LoRA trainer.
- Best-use tracks: lovable (the writeup is hosted there)
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: <!-- fill with the pushed branch name -->

## What changed and why

GRPO's rollouts are a large part of its step. Speculative decoding shortens them while sampling the target's distribution exactly. Halo takes the rollout draft as config (`rollout_draft_*`, checked against the server at startup). For Muse Glimmer 30B the draft is the release's own DFlash drafter, served 15 tokens deep and frozen; its shared embedding and head follow the policy push. With `rollout_draft_prefetch` (`halo/trainers/grpo/online.py`) the server rolls round t+1 with the weights of step t while the trainer trains on round t; each round is sampled whole by one policy version and scored under it, and the clipped PPO ratio corrects the one-step lag. The policy is a LoRA adapter, sent to the server as a merged full-weight push. `HALO_ROLLOUT_DRAFT` switches the draft on from a YAML file, so the base commit runs the same launch line.

## Result

Trained samples/s per GPU, 2x H200 on Hugging Face Jobs (1 trainer, 1 vLLM 0.32.0 server), Muse Glimmer 30B LoRA online GRPO on GSM8K, 24 completions a step (6 prompts x 4) capped at 1024 tokens, lr 1e-5, 10 steps measured 3 to 10, seed 42, medians of 3 interleaved launches a side: 0.3729 (base, plain server) to 0.7349 (this commit), speedup 1.971, noise margin 0.040. All four kit checks pass: workload, reward (0.755 against a floor of 0.677), logprob gap (0.01073 against a ceiling of 0.01212), generation length (506.5 against a floor of 467.1).

The drafter alone, synchronous and strictly on-policy (second job, same config): 0.3682 to 0.5110, 1.39x, all four checks pass. So the async overlap adds 1.44x on top of the drafter.

An earlier run at 16 completions a step and 8 steps gave 2.51x but failed the reward check by 0.011 (head median 0.708 against a floor of 0.719). With launches sharing a seed, the reward band is narrower than sampling noise at 96 measured samples. We doubled the measured samples to 192 and reran; both runs are in the artifacts.

- async frozen DFlash vs base, plain server: 0.3075 to 0.7710 (medians; means 0.306 to 0.766)
- drafting server only (no async) vs plain: 0.306 to 0.493 (1.61x, means)
- async only on a plain server vs plain: 0.306 to 0.484 (1.58x)
- async + drafter vs drafter alone: 0.493 to 0.749 (1.52x; 2 launches)

Details and raw data: `research/g2-poc/RESULTS-glimmer.md`, `research/g2-poc/results/glimmer-*/`.

## How to reproduce

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/glimmer-30b-draft-async.yaml torchrun --standalone \
  --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/glimmer-30b-online-grpo-lora10.yaml --output_dir=/tmp/halo-opt-meta-run --vllm_server_timeout=900
```

A fresh vLLM 0.32.0 server on GPU 0 per launch (flags in `notes` of the manifest; both sides carry a short `--cudagraph-capture-sizes` list, which only shortens its start), the trainer on GPU 1, started at the same moment as the server: it polls the server's liveness route up to `--vllm_server_timeout` (900 s here, 240 s by default) before its first request or NCCL group, so the server's start overlaps the trainer's imports and model load. About 4 minutes per drafting launch and 6 per plain launch. The whole measurement runs as one HF Jobs h200x2 job: `bash research/g2-poc/glimmer_hf.sh headline`.

## What it builds on

The DFlash drafter released with Muse Glimmer, vLLM 0.32's dflash speculative method, TRL's GRPO trainer. Third-party data and models: meta-models/Muse-Glimmer-30B and its assistant (Apache-2.0), GSM8K.

## Platforms used

Hugging Face Jobs (h200x2, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`): every GPU run of this track, about $28 in total (a smoke, the first headline and ablation, and the rerun's two jobs). Lovable hosts the public writeup.

## Limits

The first run's reward check failed narrowly at 96 measured samples; the rerun at 192 passes every check. Nothing trains the drafter. Rounds are one policy step stale (clipped PPO ratio). LoRA only; merged full-weight push each step; 10 steps; one model, task and GPU type; vLLM only; one trainer process. The judges' 2+2 rerun is about 26 minutes.

## Acknowledgment

- Rules read and accepted by: @benjamin-levin, 2026-12-02
