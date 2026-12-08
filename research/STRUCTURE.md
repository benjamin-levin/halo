# Branch layout

One research branch holds the work; each submitted track is that branch plus a few files.

```
db5cca3f (Halo competition base)
   |
   +-- core            every engine change + the measurement harness, model-agnostic
         |
         +-- entry-async     opt-hf       Qwen3-4B-Instruct-2507
         +-- opt-ministral   opt-mistral  Ministral-3-8B-Instruct-2512
         +-- opt-gpt-oss     opt-gpt-oss  gpt-oss-20b
         +-- opt-meta        opt-meta     Muse Glimmer 30B
         +-- opt-gemma       opt-gemma    Gemma 4 26B-A4B
```

Each track branch is `core` merged forward into it (no history rewritten: the earlier track commits stay as they were
pushed). `git diff core <track> --stat` shows what is specific to a track, and `git diff db5cca3f <track> -- halo/`
is the same for every track: the five submissions run one engine.

## core: what is shared

- `halo/`: the engine changes, none of them tied to a model.
  - Rollout draft as config (`rollout_draft_*`, checked against the engine at startup) and `HALO_ROLLOUT_DRAFT`, which
    reads the draft keys from a file so one launch line runs on the base commit and on ours
    (`halo/configs/`, `halo/models/draft/engine_config.py`).
  - The online EAGLE-3 head: trained on the hidden states the policy's loss forward already computes, off the step's
    critical path, pushed into vLLM's drafter over the policy's NCCL group (`halo/models/draft/`,
    `halo/trainers/grpo/rollout/draft_sync.py`). It arms on a multimodal composite's ids (Mistral 3, Gemma 4) and
    builds a scaled (YaRN) RoPE table when the target uses one.
  - One-step rollout prefetch (`rollout_draft_prefetch`, `halo/trainers/grpo/online.py`): the servers roll round t+1
    with the weights of step t while the trainer trains on round t; each step trains its own batch; the one-step lag
    is scored under the policy that sampled it and corrected by the clipped PPO ratio; its drift is logged.
  - Delta weight push (`halo/weight_sync/delta_push.py`, `halo/trainers/grpo/rollout/weight_push.py`): after a full
    merged-LoRA push, only the blocks the LoRA folds can move. Off unless `HALO_WEIGHT_SYNC_DELTA_PUSH=on|audit`, so
    it changes no measured run (`research/push-delta/DESIGN.md`).
  - The citation reward and the server-flag / engine-preflight fixes the online runs needed.
- `tests/`: the CPU tests of all of the above (`tests/cpu/models/test_online_draft*.py`,
  `tests/cpu/grpo/test_online_prefetch.py`, `tests/cpu/grpo/test_weight_sync_delta_push.py`, ...).
- `scripts/benchmarks/rollout_draft/`: the decode bench and its configs, and `convert_economize_eagle3.py` (renames a
  public EAGLE-3 head into vLLM's layout).
- `research/g2-poc/`: the measurement harness, one kit for every model.
  - `kit/e2e_common.py`: models, heads, server flags and every setting (arms, rounds, caps). `G2_TARGET` picks the
    module defaults: `qwen` (default), `ministral` (its settings carry their own model), `gptoss`, `glimmer`, `gemma`.
  - `g2_poc.py` (Modal: qwen and ministral settings), `hfjob_run.py` + `hf_jobs.sh <target> <stage>` (HF Jobs:
    gptoss, glimmer, gemma), `hfjob_collect.py` and `hfjob_report.py` (save a job's result, print its tables).
  - `kit/container.py` runs a setting inside the job; `kit/analyze.py` and the judge kit score it.
  - Per-model CPU probes (`kit/gptoss_probe.py`, `kit/gemma_cpu_gate.py`) and the Qwen3-4B proof-of-concept record
    (`README.md`, `WRITEUP.md`, `results/g2_poc_*`): the research that led to the engine changes.
- `research/writeup/`: the public writeup, across all five tracks.
- `competition/`: the base commit's template, unfilled.

## A track: what is specific

| Track | Branch | Files beyond core |
|---|---|---|
| opt-hf | `entry-async` | manifest; `qwen3-4b-online-grpo-long12.yaml`, `qwen3-4b-online-draft*.yaml` (the head's Hub id goes here); `results/{headline,headline-v2,ablation,async-smoke,startup-check}/`, `RESULTS.md` |
| opt-mistral | `opt-ministral` | manifest; `ministral3-8b-*.yaml`; `results/ministral-*/`, `RESULTS-ministral.md` |
| opt-gpt-oss | `opt-gpt-oss` | manifest; `gptoss-20b-*.yaml`; `results/gptoss-*/`, `RESULTS-gptoss.md`; `gptoss_hf.sh` (calls `hf_jobs.sh gptoss`) |
| opt-meta | `opt-meta` | manifest; `glimmer-30b-*.yaml`; `results/glimmer-*/`, `RESULTS-glimmer.md`; `glimmer_hf.sh` |
| opt-gemma | `opt-gemma` | manifest; `gemma4-26b-a4b-*.yaml`; `results/gemma-*/`, `RESULTS-gemma*.md`; `gemma_hf.sh` |

The manifest is `competition/submission.yaml` and `competition/SUBMISSION.md`. Configs live in
`scripts/benchmarks/rollout_draft/configs/`, results under `research/g2-poc/`. The harness on core names every
track's settings and config paths; a setting runs from the track branch, where its configs are.

## Checks

- CPU tests, in the Halo image on local Docker:
  `docker run --rm --memory 8g --cpus 4 -v $PWD:/tree:ro -w /tree -e PYTHONPATH=/tree public.ecr.aws/whitecircle/halo:hopper-1.3.0 python3 -m pytest -n 2 tests/cpu research/g2-poc/kit/test_launch.py`
- A track's harness gate (no GPU): `DRY=1 bash research/g2-poc/hf_jobs.sh <target> <stage>` on that track, or
  `modal run research/g2-poc/g2_poc.py::main --setting <setting>` without `--go`, which prints the plan and every
  arm's server and trainer command.
