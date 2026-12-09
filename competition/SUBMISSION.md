# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none. The opt-mistral rows cover Mistral Small 4 only, so this is a command of
  our own
- Best-use tracks: modal; lovable (Lovable hosts the writeup)
- Team lead: @benjamin-levin
- Branch of the public fork that holds the final code: opt-ministral

## What changed and why

Rollouts dominate an online GRPO step. A public EAGLE-3 head of Ministral 3 8B cuts them while it samples the policy's
distribution exactly. Once the rollout is short, LoRA training takes up the rest of the step. One-step async
(`rollout_draft_prefetch` in `halo/trainers/grpo/online.py`) then hides that training: the server rolls out the next
round while the trainer trains this one. Weights are pushed only between rounds. The head also trains online on the
policy's hidden states.

Two small core fixes make the online head work on this family:

- `halo/models/draft/online_term.py` arms the capture on the multimodal composite, which embeds the ids itself.
- `halo/models/draft/eagle3_head.py` builds the draft layer's YaRN table the way transformers builds the tower's.

`scripts/benchmarks/rollout_draft/convert_economize_eagle3.py` renames the public economize head to vLLM's layout and
leaves the values unchanged. `HALO_ROLLOUT_DRAFT` switches all of it on, so the base commit runs the same launch line.

## Result

Setup:

- 2x H100: one trainer, one vLLM 0.32.0 server.
- Ministral-3-8B-Instruct-2512 online GRPO with LoRA on DAPO-Math-17k.
- 16 completions a step, up to 2048 tokens, 12 steps, measured over steps 3 to 12, seed 42.
- Medians of 3 interleaved launches a side.

Trained samples/s per GPU went from 0.3575 (base, plain server) to 0.8534 (this commit). The kit's judge reads a
speedup of 2.387 with a noise margin of 0.010. All four checks pass: workload, reward (0.156 against a floor of 0.149),
logprob gap (0.00551 against a ceiling of 0.00632) and generation length (1986 against a floor of 1860).

Each async step trains its own batch. The unswapped one-step drift is 0.0053 nats, beside the 0.0055-nat engine gap.

- Online draft + async vs base, plain server (headline, medians): 0.3575 to 0.8534.

Only the headline pair is in `result.points` of the manifest (judges take the geometric mean over listed points). Ablations, superseded runs and failed runs are disclosed here and in `notes`, not listed there:

- Ablation, base commit with the drafting server (frozen public head) vs base, plain server (means): 0.3576 to 0.5036 (1.41x).
- Ablation, online draft sync vs frozen head (means; kit speedup 1.000, all checks pass): 0.5036 to 0.5060.
- Ablation, online draft + async vs online draft sync (means): 0.5060 to 0.8567 (1.69x).
- Superseded first headline, before the batch-shift fix (`research/g2-poc/results/ministral-headline/`, medians): 0.3438 to 0.7961 (2.316x); its reward check failed (head 0.119 against a floor of 0.125).

**Amdahl p.** online GRPO generation (rollout) and training both happen inside every measured step, and rl_metrics.py measures steps 3..12 with server launch time excluded, so the measured step-rate speedup s applies to the whole training run: p is about 1 and the e2e gain 1/(1-p+p/s) is about s. This is our own measurement and reasoning; the organizers' per-model p is not published.

## How to reproduce

```bash
test ! -f scripts/benchmarks/rollout_draft/convert_economize_eagle3.py || test -f /tmp/halo-heads/econ-ministral8b/model.safetensors \
  || python scripts/benchmarks/rollout_draft/convert_economize_eagle3.py /tmp/halo-heads/econ-ministral8b; \
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/ministral3-8b-draft-econ-online-async.yaml torchrun \
  --standalone --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/ministral3-8b-online-grpo-lora12.yaml --output_dir=/tmp/halo-opt-mistral-run --vllm_server_timeout=900
```

The run needs 2 H100s:

- A fresh vLLM 0.32.0 server on one GPU per launch. Its flags are in `notes` of the manifest (both sides carry
  `--cudagraph-capture-sizes 1 2 4 8 16 24 32 40 48 56 64 128 256 512`, which only shortens its start), and the head
  side adds the `--speculative-config` named there.
- The trainer on the other GPU, started at the same moment as the server: it polls the server's liveness route up to
  `--vllm_server_timeout` (900 s here, 240 s by default) before its first request or NCCL group, so the server's start overlaps
  the trainer's imports and model load. On the head side run the converter line first (seconds; the trainer's command skips
  it once the head is there).

A launch takes about 6.5 minutes on the base side and 4 on ours, server start included. Two launches a side come to
about 23 minutes.

The converter writes the head to `/tmp/halo-heads/econ-ministral8b`, so nothing outside the checkout and `/tmp` needs to
be writable. The head-side server reads it from that same path.

## What it builds on

Nothing of other participants. Published work reused:

- EAGLE-3, for the head architecture and the training-time-test chain loss.
- The public head `flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512` (apache-2.0), renamed only.
- vLLM 0.32 speculative decoding and its drafter update route.
- Our own opt-hf entry: the online head and `rollout_draft_prefetch`.

Third-party data and models: Ministral-3-8B-Instruct-2512 and DAPO-Math-17k.

Honest baseline: the frozen public head, served by vLLM on the base commit, already gives 1.41x over a plain server.
Our async overlap adds 1.69x on top of it.

## Limits

- Online draft training adds no measurable speed in 12 LoRA steps: acceptance goes from 2.40 to 2.43.
- Async trains on rounds one policy version stale (drift 0.0053 nats per token, at most 0.0077 in a step), corrected by the clipped PPO ratio, which clips 0.01% of loss tokens on average (at most 0.07% in a step).
- vLLM only. One model, task and GPU type.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @benjamin-levin, 2026-12-02
