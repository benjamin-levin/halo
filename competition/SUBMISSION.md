# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none. The opt-mistral rows cover Mistral Small 4 only, so this is a command of
  our own
- Best-use tracks: modal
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

Trained samples/s per GPU went from 0.3438 (base, plain server) to 0.7961 (this commit). The kit's judge reads a
speedup of 2.316 with a noise margin of 0.024. The workload, logprob gap and generation length checks pass. The reward
check fails, with the head median at 0.119 against the base floor of 0.125.

The reward failure comes from prefetch's one-step prompt shift, not from the policy. Async steps 3 to 12 train on
plain's batches 2 to 11. On those same batches, plain's reward is 0.108 and async's is 0.106.

- Online draft + async vs base, plain server (headline, medians): 0.3438 to 0.7961.
- Ablation, base commit with the drafting server (frozen public head) vs base, plain server (means): 0.3448 to 0.5036.
- Ablation, online draft sync vs frozen head (means; kit speedup 1.000, all checks pass): 0.5036 to 0.5060.
- Ablation, online draft + async vs online draft sync (means): 0.5060 to 0.7989.

## How to reproduce

```bash
test ! -f scripts/benchmarks/rollout_draft/convert_economize_eagle3.py || test -f /cache/heads/econ-ministral8b/model.safetensors \
  || python scripts/benchmarks/rollout_draft/convert_economize_eagle3.py /cache/heads/econ-ministral8b; \
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/ministral3-8b-draft-econ-online-async.yaml torchrun \
  --standalone --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/ministral3-8b-online-grpo-lora12.yaml --output_dir=<empty dir>
```

The run needs 2 H100s:

- A fresh vLLM 0.32.0 server on one GPU per launch. Its flags are in `notes` of the manifest, and the head side adds the
  `--speculative-config` named there.
- The trainer on the other GPU.

A launch takes about 7.5 minutes on the base side and 4.7 on ours, server start included. Two launches a side come to
about 25 minutes.

## What it builds on

Nothing of other participants. Published work reused:

- EAGLE-3, for the head architecture and the training-time-test chain loss.
- The public head `flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512` (apache-2.0), renamed only.
- vLLM 0.32 speculative decoding and its drafter update route.
- Our own opt-hf entry: the online head and `rollout_draft_prefetch`.

Third-party data and models: Ministral-3-8B-Instruct-2512 and DAPO-Math-17k.

Honest baseline: the frozen public head, served by vLLM on the base commit, already gives 1.46x over a plain server.
Our async overlap adds 1.58x on top of it.

## Limits

- The kit's reward check fails from the one-step prompt shift described above.
- Online draft training adds no measurable speed in 12 LoRA steps: acceptance goes from 2.40 to 2.43.
- vLLM only. One model, task and GPU type.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @benjamin-levin, 2026-12-02
