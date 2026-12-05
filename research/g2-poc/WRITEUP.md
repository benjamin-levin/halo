# Online EAGLE-3 drafts for async RL: Qwen3-4B GRPO rollouts that keep their speculative head in step with the policy

Draft of the public writeup (to be published on a Hugging Face Space at submission time). Team lead: @benjamin-levin.

## What we did and why

The rollout phase dominates online GRPO: the trainer waits while vLLM decodes the group's completions one token per
forward. Speculative decoding with an EAGLE-3 head cuts the number of target forwards per token, and it samples the
target's distribution exactly, so the trained rows and their log-probs keep their meaning. The catch in RL is that the
policy moves every step while a released head was trained on the release: its acceptance decays as training goes on.

This entry makes Halo own the draft:

1. **A rollout draft as a Halo config** (`rollout_draft_*`, `halo/configs/grpo.py`): the method, head and depth the
   rollout servers must serve. The startup preflight refuses a server that drafts otherwise
   (`engine_preflight.py`), and the settings a drafting server cannot serve beside (`min_p`, a served adapter, R3's
   prefix cache) are refused at config time.
2. **An online EAGLE-3 head** (`halo/models/draft/`, `halo/trainers/grpo/rollout/draft_sync.py`): the trainer keeps a
   replica of the head, trains it with the test-time-training chain loss on the hidden states its own loss forward
   already computes (detached from the policy's graph), and pushes it into vLLM's drafter after every policy push
   (`/start_draft_weight_update`, a vLLM 0.32.0 route) over the same NCCL group.
3. **Off the critical path** (`rollout_draft_overlap`): the loss forward only holds the taps; the head's chain loss
   and gradient reduction are queued on the trainer's stream after the weight pushes, so the trainer GPU runs them
   while it waits on the rollouts. Chunked chain loss over rows keeps its peak memory at 1.3 GiB live in the loss
   forward (was 17.5 GiB, which ran out of memory at step 19).
4. **A launch-line switch** (`HALO_ROLLOUT_DRAFT`, `halo/configs/parser.py`): a YAML of `rollout_draft_*` keys merged
   into the config, so the measured launch line runs unchanged on the base commit, which ignores the variable.

## Results (2x H100: one vLLM server GPU, one trainer GPU; Qwen/Qwen3-4B-Instruct-2507; GSM8K)

### The measured comparison (the submission's command)

One Modal container, 3 launches per arm rotated, a fresh server per launch, Qwen3-4B online GRPO on GSM8K, 16
completions a step capped at 384, lr 1e-6, 20 steps measured 3 to 20, scored with the base commit's `rl_metrics.py`
and judged with the kit's `judging.judge_rl_point` (`results/g2_poc_entry_result_20261204-175937.json`). All 9
launches finished 20 steps, the parity probe read 0.0 nats everywhere, every draft session finished (20 of 20).

| | base, plain server | base, drafting server (frozen public head) | this commit, online head |
|---|---|---|---|
| samples/s/GPU, median [launches] | 3.142 [3.067, 3.144, 3.142] | 4.465 [4.410, 4.465, 4.486] | 4.020 [3.922, 4.020, 4.148] |
| rollout ms per decode step | 4.78 | 2.55 | 2.86 |
| rollout s per step / sync s per step | 1.68 / 0.24 | 0.92 / 0.24 | 1.04 / 0.30 |
| acceptance length, mean / slope per policy version | - | 2.50 / -0.0050 | 2.73 / +0.0213 |
| reward / log-prob gap / mean length | 0.89 / 0.0060 / 249 | 0.86 / 0.0061 / 262 | 0.86 / 0.0062 / 266 |

- The measurement is clean: plain's launches agree to 1.4% (sd), and every pair resolves outside the kit's noise
  margin. The cap does what it was chosen for: nearly every step reaches 384 tokens, so the rollout's length does not
  follow the sampled answers.
- Online vs plain: 1.280x (margin 0.097). The kit's reward check fails for both drafting arms against the three plain
  launches (head median 0.858 / 0.861 vs floor 0.865), within sampling noise of ~0.02 per launch at 288 completions.
- The online head tracks the policy: slope difference online - frozen +0.026 [+0.016, +0.036] per version, acceptance
  9% higher on average.
- But the frozen head, served by vLLM to the base commit with no Halo change, is faster: 4.465 vs 4.020. Online's
  rollout phase is 0.12 s longer per step despite the higher acceptance, and its sync 0.06 s longer (the draft push).
  The likely cause of the rollout gap is host time: `OnlineDraft.launch()` issues the head's chunked chain loss and
  backward from the trainer's Python thread right before TRL sends the rollout request, so the request leaves later.
- Fix (not yet measured): the launch now hands the captures to a worker thread that issues the head's training, so
  the request leaves at once; the reduction and update run as the rollouts return (`draft/finish_s` logs the wait),
  and the head is pushed every 2nd policy push. `--setting entry_fix` (frozen and online x3) answers it.

### Supporting evidence (research/g2-poc/README.md, results/)

Live RL, GSM8K, completions capped at 384, policy lr 5e-6, 30 steps, plain / frozen head / online head, 3 launches
each in one container, rotated (`gsm_stable`):

| | plain | frozen head | online head |
|---|---|---|---|
| rollout ms per decode step | 4.56 [4.48, 4.63] | 2.83 [2.58, 3.09] | 2.88 [2.36, 3.40] |
| samples/s/GPU | 3.69 [2.49, 4.89] | 4.22 [4.04, 4.39] | 4.40 [3.23, 5.56] |
| acceptance length (mean) | - | 2.30 | 2.64 |
| acceptance slope per policy version | - | -0.0056 [-0.0090, -0.0022] | +0.0023 [-0.0034, +0.0080] |
| trainer-engine log-prob gap | 0.0064 | 0.0077 | 0.0058 |

- The frozen head decays as the policy moves and the online head holds: online-minus-frozen slope +0.0079 per version
  [+0.0013, +0.0146].
- The kit's log-prob gap check passes for online against 3 plain launches; the parity probe reads the same as plain.
- Samples/s bands overlap at this lr: the launches' policies drift apart in length (148 to 373 tokens mean), and
  samples/s rises as completions shorten. That is why the measured command runs at the recipe's lr with a cap that
  nearly every step reaches.

Replay on fixed policy snapshots (same 64 GSM8K test prompts, fixed per-sample seeds, 16 rounds):

| policy | mode | acceptance length | decode tok/s |
|---|---|---|---|
| step 0 (release) | no draft | - | 2573 [2395, 2752] |
| step 0 | public head | 2.41 [2.36, 2.46] | 4636 [4320, 4953] |
| step 15 | public head (frozen) | 2.60 [2.54, 2.66] | 5050 [4655, 5445] |
| step 15 | online head | 2.87 [2.78, 2.95] | 5549 [5137, 5961] |

Online minus frozen at step 15, paired by round: acceptance +10.5% [+9.0, +11.9], decode tok/s +9.9%.

Overlap cost: online's loss forward equals frozen's (0.111 vs 0.120 s/step); the only cost left is the draft push,
+0.04 s per step.

## How to reproduce

Server (GPU 0, the Halo vLLM 0.32.0 image), started fresh for each launch:

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --port 8000 \
  --dtype auto --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs --no-enable-prefix-caching --gpu-memory-utilization 0.85 --max-model-len 2048 \
  [head only:] --speculative-config '{"method": "eagle3", "model": "taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3",
  "revision": "75313dfbc1b77b356c9315e6533d5b05a523dc34", "num_speculative_tokens": 3}'
```

Trainer (GPU 1, the Halo image, from the checkout root; the base checkout gets
`scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo.yaml` copied in, unchanged):

```bash
HALO_ROLLOUT_DRAFT=scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml \
  torchrun --standalone --nproc_per_node=1 scripts/training/grpo/online.py \
  scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo.yaml --output_dir=<empty dir>
```

Score each launch with the base checkout's `scripts/benchmarks/reference/rl_metrics.py grpo-online <dir> --config
<config> --gpus 2`, and judge base against head with the kit's `judging.judge_rl_point` and the rl row's four checks
(workload, reward, logprob_gap, generation_length). `research/g2-poc/g2_poc.py --setting entry` runs the whole
comparison in one Modal container.

## Platforms used

- **Modal**: every GPU run. One 2x H100 container per job (12 CPU cores, 96 GiB), the Halo hopper image plus a vLLM
  0.32.0 venv with Halo's server patches. The PoC runs and the entry measurement (30.2 min, about $4.99) are listed in
  research/g2-poc/README.md.
- **Modal, a better starting head**: we also built the EAGLE-3 data and training pipeline for Qwen3-4B
  (`scripts/draft_data/`, `draft_train.py`): 57M rows of the policy's own responses (~$13.6 of data generation) and
  one head training run (~$5.7). On 400 unseen prompts (vLLM, greedy) its acceptance length at k=5 is 2.61, against
  1.97 for the public head; at concurrency 64 and k=3 it serves 12.5k tok/s, 1.60x no draft. It is not in the measured entry yet: the rerun downloads only public models, so it has to be on the Hub first.
- **Hugging Face**: the model (Qwen/Qwen3-4B-Instruct-2507), the public EAGLE-3 head
  (taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3) and GSM8K are pulled from the Hub at pinned revisions.

## Third-party materials

- Qwen3-4B-Instruct-2507 (Qwen team), GSM8K (OpenAI), the EAGLE-3 head taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3.
- EAGLE-3 (Li et al., 2025) for the head architecture and the test-time-training chain loss; vLLM for speculative
  decoding and the drafter update route.

## Limits

- One model (Qwen3-4B, dense), one task (GSM8K), one GPU type (H100), single trainer rank.
- vLLM only (SGLang takes no draft update). The online head refuses TP/CP/PP trainers; the environmental (async)
  trainer trains the head inline, not overlapped.
- The draft push adds ~0.04 s per step; at a policy that barely moves, a frozen head is about as fast.
- Speculation needs prefix caching off, on both sides of the comparison here.
