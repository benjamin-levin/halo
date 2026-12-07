# opt-mistral: online draft + async GRPO on Ministral-3-8B (2026-12-07)

`mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d2`), online GRPO with LoRA (r 32 on the language
model's seven projections, lr 1e-5) on DAPO-Math-17k: 16 completions a step (4 prompts x 4), up to 2048 tokens, 12
steps. 2x H100 on Modal: GPU 0 serves rollouts with vLLM 0.32.0, GPU 1 trains the policy and the draft head. Every arm
runs the same config file, `scripts/benchmarks/rollout_draft/configs/ministral3-8b-online-grpo-lora12.yaml`. The
judges' `rl_metrics` checks are applied over steps 3 to 12. Means ± sd over launches unless marked as medians.

## Headline: 2.32x over plain; 3 of 4 judge checks pass, reward fails by 0.006

Three interleaved repeats of each arm in one container (`results/ministral-headline/`). Plain is the unchanged base
commit (`db5cca3f`) with a plain server. Head is this branch with `HALO_ROLLOUT_DRAFT` set to
`ministral3-8b-draft-econ-online-async.yaml`. That file serves a public EAGLE-3 head, trains it online and turns on
one-step async (`rollout_draft_prefetch`).

| Arm | samples/s/GPU | step s | reward | logprob gap | length | acceptance |
|---|---|---|---|---|---|---|
| plain (base) | 0.3448 ± 0.0019 | 23.2 | 0.160 | 0.00569 | 1968 | |
| online draft + async (head) | **0.7989 ± 0.0070** | 10.0 | 0.106 | 0.00588 | 1993 | 2.42 |

The kit's own judge (`judging.judge_rl_point`, base tree) uses medians:

| Check | Value | Bound | Result |
|---|---|---|---|
| speedup | 2.316 (0.3438 to 0.7961) | noise margin 0.024 | pass |
| workload | same config sha and training_args | | pass |
| reward | 0.119 | floor 0.125 | **FAIL** |
| logprob gap | 0.00587 | ceiling 0.00627 | pass |
| generation length | 1987 | floor 1865 | pass |

**Why reward fails: the one-step prompt shift, not the policy.** Under prefetch, step t trains on the round requested
at step t-1, so the async arm sees batch t-1 at step t (the cold step 0 rolls its own batch twice). With 4 prompts a
step, the reward depends on which prompts a step draws, and the per-step rewards line up shifted by one:

- plain steps 2 to 11: mean 0.108. async steps 3 to 12, the same prompts: 0.106.
- Plain's step 12 batch is easy (0.52 mean reward). Async never samples it inside the window.
- Every sync arm draws the same batches as plain, and their reward matches plain's: frozen draft 0.185, online sync
  0.169, plain 0.160.

The fix belongs to the shared async code (`halo/trainers/grpo/online.py`): request the next step's own batch instead
of re-requesting this step's, which takes a peek at the dataloader. With that fix the window would compare the same
prompts. It was not applied here, since the code is shared with the opt-hf entry.

**Staleness numbers.** The unswapped one-step drift `|log pi_t - log pi_(t-1)|` (`prefetch/drift_mean`) is 0.0050 nats
on the async arm. The engine gap is 0.0059 nats. The trainer waits 2.0 s a step for the prefetched round
(`prefetch/wait_s`), so the step is bound by rollout (about 9 s with the draft), with training hidden behind it.

## Ablation: where the 2.32x comes from

Second job: frozen draft and online sync, 3 interleaved repeats each (`results/ministral-ablation/`). It used the same
config, hardware type and step window. Every judge check passes for online sync against frozen.

| Arm | samples/s/GPU | step gain | cumulative vs plain | rollout s/step | acceptance | reward | gap |
|---|---|---|---|---|---|---|---|
| plain (headline job) | 0.3448 ± 0.0019 | | 1.00x | 16.4 | | 0.160 | 0.00569 |
| frozen public head (server flag, base tree) | 0.5036 ± 0.0007 | +46% | 1.46x | 9.3 | 2.40 | 0.185 | 0.00557 |
| + online draft training, sync | 0.5060 ± 0.0016 | +0.5% (kit: 1.000, inside the 1.1% margin) | 1.47x | 9.2 | 2.43 | 0.169 | 0.00560 |
| + one-step async (headline job) | 0.7989 ± 0.0070 | +58% | **2.32x** | 3.0 (critical path) | 2.42 | 0.106 | 0.00588 |

- **What is ours.** The server flag alone gives 1.46x. Async is the step that is ours: it adds 1.58x on top of the
  flag (0.5036 to 0.7989). Once speculation has cut the rollout to about 9 s, LoRA training (about 8 s) is half the
  step, and async hides it.
- **Online training adds nothing measurable here.** Acceptance rises from 2.40 to 2.43, and the rate gain stays inside
  the noise. In 12 LoRA steps at lr 1e-5 the policy barely moves away from the release the head was trained on. The
  online path costs nothing either (sync arm 0.5060 against frozen 0.5036).
- **Caveat.** Plain and async come from the headline job, and frozen and online sync from the ablation job. Both jobs
  ran at the same time, on the same config and hardware type.

## The draft and the two core fixes it needed

- **Draft choice.**
  - Hub search found one public EAGLE-3 head for this model: `flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512`
    (revision `b6c41ad1`, apache-2.0). It has 428M parameters, a 32768-token draft vocabulary, an own head, and taps
    (2, 17, 31). It was trained on the model's own outputs, 31M tokens.
  - It ships in economize's format (`economize_model.safetensors`, `eagle3.*` keys).
  - `scripts/benchmarks/rollout_draft/convert_economize_eagle3.py` renames it to vLLM's `Eagle3LlamaForCausalLM`
    layout and writes a Llama `config.json` with the tower's YaRN table. The values are unchanged.
  - It served at acceptance 2.4 (per position 0.70 / 0.45 / 0.28 at k=3) on the first try.
  - The other candidates were not needed: `draft_model` with the 3B, which shares the tokenizer; `ngram`; or async only.
- **Multimodal wrapper.** `Mistral3ForConditionalGeneration` embeds the ids itself and calls the text tower with
  `inputs_embeds` alone. `DraftForwardTerm` refused that forward, and the CPU test reproduces the `ValueError`. The fix
  in `online_term.py` (+8 lines) arms the capture on the composite (`input_embedding_backbone`), which sees the ids
  before the embedding runs.
- **YaRN draft table.** The tower uses YaRN (factor 16, theta 1e6), which economize's draft layer and vLLM's Llama
  draft layer both read. Halo's online head turned with plain RoPE. `eagle3_head.py` now builds a scaled table from
  transformers' own initializer (+30 lines), and it matches `Ministral3RotaryEmbedding` to 1e-5.
- **Tests.** `tests/cpu/models/test_online_draft_mistral3.py` covers the composite capture, LoRA through PEFT, the
  no-grad pass and the YaRN table. All 63 draft tests pass.
- **Server.** vLLM serves the release over its `config.json` route
  (`--config-format hf --load-format hf --tokenizer-mode hf`), so it uses the trainer's own tokenizer and template. The
  llama-4 query scale starts at 16,384 positions, past the 4,096 window.
- **Chat template.** The config's system prompt keeps the Hub template from adding its dated default prompt, so a row
  renders the same on any day.
- **LoRA, not full fine-tuning.** Full fine-tuning of 8.5B parameters with AdamW needs over 130 GB on the one trainer
  GPU. With LoRA, the policy is pushed to vLLM merged, as full weights; `rollout_adapter_sync` refuses this family and
  speculative decoding.

## Judges' 2+2 rerun

Measured walls per launch, each including server start, trainer and scoring: plain 447 s and async 279 s with a warm
compile cache. The first cold launch takes 541 s / 346 s. Two of each come to about 24 to 25 minutes of the 30.

## Cost

| Job | Modal app | Minutes | Cost (upper bound) |
|---|---|---|---|
| smoke (4 steps, async + plain) | ap-IwW3hNy0O8FxgTKVr3zNBp | 10.5 | $1.74 |
| headline | ap-lKXYcpnJL6hQLbnKQsVZYR | 39.8 | $6.57 |
| ablation | ap-nKMSzNkTIuviPpFYa37VvJ | 33.3 | $5.50 |
| **total** | | | **$13.81** |

## Reproduce

```bash
git archive db5cca3f | tar -x -C <base>; mkdir -p <base>/scripts/benchmarks/rollout_draft/configs
cp scripts/benchmarks/rollout_draft/configs/ministral3-8b-online-grpo-lora12.yaml <base>/scripts/benchmarks/rollout_draft/configs/
G2_BASE_TREE=<base> modal run research/g2-poc/g2_poc.py::main --setting ministral_headline --go
G2_BASE_TREE=<base> modal run research/g2-poc/g2_poc.py::main --setting ministral_ablation --go
```
