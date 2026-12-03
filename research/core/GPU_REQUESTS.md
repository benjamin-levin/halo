# GPU requests from the core (branch `spec-core`)

Nothing here has run. Each request needs Ben's approval; run them one at a time, in order. Costs assume Modal H100 at
about $4/GPU-hour (check the current price before approving); times include model download and server start.

All commands run from a clean checkout of `spec-core` and write outside the tree.

## G1 (ran 2026-12-03, $1.81): decode A/B of the public EAGLE-3 head, fixed k=3 vs auto schedule (1x H100, Modal)

Validates the benchmark itself (noise across 3 repeats, counter reading) and the verify-cost depth choice, on the
measurement we already have one point for.

- Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0` (vLLM 0.32.0, Model Runner V2), 1x H100, checkout mounted at
  `/workspace`, `HF_HOME` on a Modal volume.
- Command (the job is the vLLM container, so the bench starts `vllm serve` itself):
  ```bash
  cd /workspace
  python3 scripts/benchmarks/rollout_draft/decode_bench.py ab --launcher process \
    --config scripts/benchmarks/rollout_draft/configs/gpt-oss-20b-gsm8k-eagle3.json --out-dir /out/g1-k3
  python3 scripts/benchmarks/rollout_draft/decode_bench.py ab --launcher process \
    --config scripts/benchmarks/rollout_draft/configs/gpt-oss-20b-gsm8k-eagle3-auto.json --out-dir /out/g1-auto
  ```
  Each `ab` = 2 server launches (plain, draft), 2 warm-up rounds + 3 repeats x 8 rounds of 8 concurrent sequences
  (2 GSM8K test prompts x 4 samples, temperature 1, 1024 max tokens).
- Time / cost: about 2 x 20 min = 40 min, about $3.
- Result (coordinator's run, stock vllm-openai v0.32.0 + Halo's source patch, V2 runner; Volume
  `hf-cache:/core_g1/20261203-004501/`): plain 671/689/680 tok/s; k=3 1.129x (95% band 1.103-1.156), acceptance length
  1.93, per position 0.494/0.273/0.162; the old auto pick (k=5) 1.066x (1.031-1.102). These are round numbers: a
  GSM8K round drains to 1-3 active sequences while its longest completion finishes. The coordinator's server profile
  (`~/fast/server_profile_result.json`, GPU 98.6% busy, offline and server alike) gave the per-step costs the model is
  now fitted to (`ROLLOUT_SERVER`): 7.6 ms plain at 8 active, 10.2 ms to verify 32 rows, 0.47 ms per draft step. The
  auto schedule is per current batch and the auto config holds the new one; the bench now also reports the server's
  ITL and decode ms per token, the steady state round tok/s hides.
- Then: the same with the fine-tuned head from `~/fast/draft_ft.py` when it lands (swap `draft.model`), which is what
  the auto schedule's acceptance defaults (0.59 / 0.65) describe.

## G2: online draft end to end on the reference row (3x H100, one node)

The first live use of `/start_draft_weight_update` on Model Runner V2 and of the trainer-side head. Needs 3 GPUs
because the reference GRPO row is a server GPU plus an EP2 trainer; no single-GPU shape exercises the push.

- Host: one 3x H100 node with Docker (Modal does not run compose; an HF Jobs or rented node does). Images:
  `public.ecr.aws/whitecircle/halo:vllm-0.32.0` (`VLLM_IMAGE`) and `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Command:
  ```bash
  HALO_SCRATCH=<large dir> HF_HOME=<large dir>/hf VLLM_CUDA_DEVICES=0 \
    VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 \
    bash scripts/benchmarks/rollout_draft/run.sh \
      scripts/benchmarks/rollout_draft/configs/gpt-oss-20b-gsm8k-eagle3-online.json e2e
  ```
  Plain server + the row's trainer for 10 steps, then the drafting server + the trainer with
  `rollout_draft_online: true`, each read by the kit's `rl_metrics.py`.
- Time / cost: about 45 min on 3 GPUs, about $9.
- Pass: the drafting side finishes all 10 steps; the parity probe and `sampling/sampling_logp_difference/mean` match
  the plain side's (the draft push must not disturb the target, the open risk in INTERFACES.md section 5);
  `draft/ce` falls and `draft/top1` rises over the steps; the server log shows each draft session finishing.
  Fail modes to read: the route refusing (then the specified `docker/vllm` patch), the target's decode changing
  after a draft push (shared embedding restored wrongly by the layerwise reload).

## G3 (after G1 and G2 pass): samples/s with and without the online draft (3x H100)

The same command as G2 with `launches: 3` and `--max_steps=20` (the row's own length), for the manifest's >= 3 repeats
per side. About 2.5 h on 3 GPUs, about $30. Ask again with G1/G2 numbers before running it.
