# Rollout-draft core: interfaces for the per-family pipelines

Branch `spec-core` (from `work`). Every per-family pipeline (Muse Glimmer, Mistral Small 4, Nemotron 3.5 Lightning,
Inkling-2, Qwen3.5/3.8, gpt-oss, Gemma 4) plugs in through the pieces below. Nothing here is family-specific: a family
pipeline supplies a draft checkpoint (or uses its MTP tail), measured acceptance numbers, and a recipe.

Status legend: **done** = implemented with CPU tests; **GPU-pending** = code done, needs the GPU run named in
`GPU_REQUESTS.md` to validate.

## 1. Config keys (GRPO online + environmental) — done

Declared on `RolloutDraftArguments` (`halo/configs/grpo.py`), mixed into `OnlineGRPOScriptArguments` and
`AsyncRolloutConfig`, so any `scripts/training/grpo/{online,environmental}.py` recipe takes them. Unset
`rollout_draft_method` = no draft and no check (every other key must then stay at its default).

| key | type / default | meaning |
|---|---|---|
| `rollout_draft_method` | `eagle3 \| eagle \| mtp \| ngram \| draft_model \| dflash`, unset | what the server drafts with (eagle = EAGLE-1, e.g. Mistral Small 4; dflash: drafter required, chain only, k <= 15) |
| `rollout_draft_model` | str, unset | Hub id or path of the draft checkpoint: required for eagle3, eagle, draft_model, dflash; optional for mtp (a separate MTP checkpoint such as Gemma 4's `-assistant` drafts; unset = the served checkpoint's own tail); refused for ngram |
| `rollout_draft_revision` | str, unset | its revision |
| `rollout_draft_tokens` | int 3 | chain depth k (vLLM `num_speculative_tokens`); the cap under `auto` |
| `rollout_draft_topk` | int 1 | branches per draft step (SGLang tree; vLLM 0.32 drafts a chain and refuses >1) |
| `rollout_draft_tree_tokens` | int, unset | SGLang verify budget per sequence (> k) |
| `rollout_draft_ngram_max` | int 4 | ngram `prompt_lookup_max` |
| `rollout_draft_shape` | `fixed \| auto` | `auto`: depth per batch size from the verify-cost model (vLLM `num_speculative_tokens_per_batch_size`) |
| `rollout_draft_gpu` | `H100 \| H200 \| B200 \| B300 \| RTX 6000 PRO` | GPU of the server, for `auto` |
| `rollout_draft_first_acceptance` / `rollout_draft_later_acceptance` | 0.59 / 0.65 | acceptance at position 1, and at each later position given its parent, for `auto` (from the decode benchmark) |
| `rollout_draft_max_batch` | int 256 | largest batch the `auto` schedule covers (server `--max-num-seqs`) |
| `rollout_draft_online` | bool false | train the eagle3 head during GRPO and push it with the policy (vLLM only) |
| `rollout_draft_learning_rate` | 1e-5 | AdamW lr of the online head |

Fail-loud validation (config time): method/model pairing, ranges, `auto` needs a GPU and a chain, `online` needs
eagle3; environmental adds `rollout_min_p > 0`, `rollout_adapter_sync`, `routing_replay: rollout`, online on SGLang.
Script time (`resolve_rollout_draft`): `mtp` on a config declaring no MTP layers, `ngram` on linear-attention families,
online under TP/CP/PP; online GRPO also refuses `min_p > 0`.

## 2. Launching the server — done

`python scripts/inference/rollout_draft_args.py <config.yaml> [--backend vllm|sglang] [--set key=value]` prints
what the server takes (vLLM: the `VLLM_SPECULATIVE_CONFIG` JSON for `docker-compose.vllm.yml`; SGLang: the flags for
its extra args) and, under `auto`, the chosen depth per batch-size range with the modelled speedup. Library form:
`halo.models.draft.engine_config` — `DraftRequest`, `build_vllm_speculative_config`, `build_sglang_speculative_args`,
`render_engine_draft_args`, `reject_unservable_draft`.

## 3. Startup preflight — done

`ServerRequirements.draft` (`halo/trainers/grpo/rollout/engine_preflight.py`): the trainer reads each server's draft
off `/server_info` (vLLM `vllm_config.speculative_config`; SGLang `speculative_algorithm`, `speculative_num_steps`,
`speculative_eagle_topk`, `speculative_draft_model_path`) into `ServerFlags.draft: ServedDraft` and refuses a server
whose method, depth, branching or draft checkpoint differ from the run's, naming the exact launch argument. A
`single_group` fleet must also agree on the draft (it is a compared flag).

## 4. Verify-cost model and draft shape — done (calibrated on H100 + gpt-oss-20b: offline point and server profile)

Serving profiles (`ServingProfile`): `OFFLINE_ENGINE` (vLLM LLM API) and `ROLLOUT_SERVER` (Halo's vLLM server, the
default): 0.1 ms fixed per step, effective bandwidth 1.095x the byte count's, routing locality 0.75 (a sequence's
extra verify rows mostly reuse its experts), about 0.44 ms per draft step; fitted to 7.6 ms plain and 10.8 ms per k=3
step at 8 active sequences.
Note: the fit uses unprofiled step times only: 7.6 ms is the server ITL, and the k=3 step is the profiled 11.5 ms scaled
by the profiler's plain ratio 7.6/8.1 (the torch profiler adds about 0.5 ms per step); never pair 7.6 with 11.5. The schedule is by current active batch (vLLM's per-batch-size lookup), which matters because an
on-policy round drains to its longest completions; `drained_round_speedup(...)` models a round over given lengths.

`halo.models.draft.verify_cost`: `build_model_cost(hf_config)`, `GPU_ROOFLINES[name]`, `verify_ms(gpu, cost, batch, tokens)`,
`resolve_draft_shape(gpu, cost, batch, DraftAcceptance(first, later), max_depth, max_width)` → `DraftShape(depth,
width, nodes, tokens_per_round, speedup)`, `resolve_per_batch_tokens(...)` → vLLM's per-batch schedule. A port of
`research/roofline/roofline.py` (branch `rollout-draft`) without the L2/overlap strategies. Family pipelines should
measure their own acceptance with the decode benchmark and pass it via the two acceptance keys.

## 5. Online draft training (method 1) — trainer side done, GPU-pending

- `halo.models.draft.eagle3_head.Eagle3DraftHead` / `load_eagle3_head(source, revision, target_vocab=)`: a trainable
  EAGLE-3 head in vLLM's `Eagle3LlamaForCausalLM` checkpoint layout (`fc`, `midlayer.*`, `norm`, `lm_head`, `d2t`;
  optional `embed_tokens`). Taps = `eagle_config.eagle_aux_hidden_state_layer_ids` (vLLM's convention: the residual
  stream entering layer i), default `(2, L/2, L-3)`.
- `halo.models.draft.online_term.DraftForwardTerm(model, head, taps)`: hooks on the policy backbone. Only a
  grad-enabled training forward arms it. Token embeddings are read where the engine's drafter reads them: the
  output of the target's input-embedding module divided by its `embed_scale` where it has one (HF Gemma scales inside
  the module by sqrt(hidden); vLLM's Gemma 4 scales in `embed_input_ids`, outside the shared `embed_tokens` table, so
  the drafter sees unscaled rows). Each new family must be checked the same way (its vLLM `embed_input_ids` against
  its HF embedding module). (no-grad old-policy/ref passes and reentrant recomputes are skipped). Taps and
  input embeddings are held detached; the head's CE on the sampled token t+2 is backpropagated into the head alone
  (`mtp_train_scope: detached` semantics). Hard CE on on-policy samples is an unbiased estimate of the CE to the
  policy's own distribution, so no target logits are needed.
- `halo.trainers.grpo.rollout.draft_sync.OnlineDraft(model, args)`: one replica per rank; `step()` (COLLECTIVE,
  from a `TrainerCallback.on_step_end`) all-reduces grads and counts and steps AdamW; logs `draft/ce`,
  `draft/top1`, `draft/scored_positions`. `push(sender, step)` (COLLECTIVE) runs on the forwarding rank right after
  the policy push in the same sync span: a draft session via `select_session_target(True)`.
- Weight sync: `WeightSyncClientBase.DRAFT_SESSION_OPEN_ENDPOINT` (vLLM: `/start_draft_weight_update`, a route vLLM
  0.32.0 ships: the worker retargets its NCCL transfer engine at the drafter for the session and closes it with the
  usual `/finish_weight_update`). `select_session_target(draft)` exists on the client, `WeightSyncGroup` and
  `WeightSyncPool`. SGLang has no draft-update route of its own (its policy push already fans out to the draft
  runner for tensors the draft shares, which does not reach a separate EAGLE-3 head), so online + SGLang is refused.
- Model Runner V2 check (raised by the Nemotron agent, re-verified against the v0.32.0 tag source, which is what
  `Dockerfile.vllm` builds from): `GPUModelRunner.get_draft_model()` (`vllm/v1/worker/gpu/model_runner.py`) returns
  `speculator.model` whenever the speculator is a `DraftModelSpeculator`. `EagleSpeculator` and `MTPSpeculator`
  (`spec_decode/eagle/speculator.py`, `spec_decode/mtp/speculator.py`) both subclass `TargetDependentARSpeculator`,
  which subclasses `DraftModelSpeculator`, and `load_model` sets `self.model`. So at v0.32.0 the route resolves a
  drafter for EAGLE-3 and MTP; it is `None` only for speculators outside that base (ngram, extract_hidden_states, and
  the DFlash/DSpark families if they do not subclass it). Worker side: `Worker.supports_draft_weight_updates()` also
  needs `speculative_config.draft_model_config`, which an eagle3 launch sets. **Not yet shown on a GPU**, so the
  fallback stays specified: if G2 finds the route refusing or the reload corrupting the drafter, add
  `docker/vllm/patches/vllm_draft_reload_patch.py` (a `sitecustomize` row on `vllm.v1.worker.gpu_worker`) that
  retargets the NCCL engine at `model_runner.speculator.model` directly, plus a `Dockerfile.vllm` build assertion,
  which is a sensitive-path change needing Ben's approval and an image rebuild.
- Open risk for G2: the drafter shares the target's `embed_tokens` module (the head ships none), and the NCCL engine
  runs a layerwise reload over the drafter, which moves every drafter module, the shared embedding included, to meta
  and restores those that received nothing at finalize. G2 checks that the target still decodes correctly after a
  draft push, not only that acceptance moves.

## 6. Benchmark — done (CPU-tested parsing), GPU-pending numbers

`scripts/benchmarks/rollout_draft/` (new files; the reference kit is untouched):

- `decode_bench.py` (stdlib only): fixed prompts (`prompts/gsm8k_test_64.jsonl`), fixed per-request seeds, the
  recipe's rollout shape (concurrency, temperature, max tokens, system prompt), 1 warm-up + N timed repeats against a
  running server; reads vLLM's `/metrics` before/after each repeat for acceptance length and per-position
  acceptance; writes JSON.
- `run.sh`: one node, one command; starts the vLLM compose server plain, runs the bench, restarts it with the draft,
  runs it again (>= 3 repeats each side, sides interleaved per launch), and prints the comparison. `MODE=e2e` runs
  the reference row's GRPO trainer with `log_phase_times: true` per side instead.
- `configs/*.yaml`: one per model/shape.

## Contracts for family pipelines

1. Produce an EAGLE-3 checkpoint in the vLLM layout (or rely on a released MTP tail) and name it in the recipe.
2. Measure plain vs draft with `run.sh` (decode mode first, then e2e) on one GPU; put the per-position acceptance into
   `rollout_draft_first/later_acceptance` and try `rollout_draft_shape: auto`.
3. For online training, the family's decoder layers must take the residual stream as their first positional argument
   (true for every HF decoder layer Halo trains) and the run must be FSDP2/EP/ETP.

## Sensitive-path changes (need Ben's file-by-file approval; `.github/sensitive-paths`)

| file | change | why | blast radius |
|---|---|---|---|
| `halo/weight_sync/clients/base.py` | `ServedDraft`, `ServerFlags.draft` (default `None`), `DRAFT_SESSION_OPEN_ENDPOINT = None`, `select_session_target()`, `open_update_session` picks the draft route when selected | read the served draft; open a draft-model session | every engine client; default path unchanged (flag false, endpoint unused). `draft` joins the single_group flag comparison, so a fleet disagreeing on drafts is now refused |
| `halo/weight_sync/clients/vllm.py` | parse `speculative_config` into `ServedDraft`; `DRAFT_SESSION_OPEN_ENDPOINT = "/start_draft_weight_update"` | as above | vLLM preflight; no change to the push wire |
| `halo/weight_sync/clients/sglang.py` | parse `speculative_*` into `ServedDraft` (EAGLE told apart from MTP by draft path) | as above | SGLang preflight only |
| `halo/weight_sync/group.py`, `halo/weight_sync/pool.py` | `select_session_target()` forwarding to members/clients | draft push through a pool or group | none unless called |
| `halo/trainers/grpo/rollout/engine_preflight.py` | `ServerRequirements.draft`, `_draft_refusals` | fail loud on a server drafting other than the run names | only runs that set `rollout_draft_method` |
| `halo/trainers/grpo/rollout/weight_push.py` | one Protocol method (`select_session_target`) on `WeightSyncSender` | type of the draft push | none at runtime; the halo-sync agent also edits this file, so this one-line Protocol addition is the only overlap |
| `halo/trainers/grpo/rollout/draft_sync.py` (new) | `resolve_rollout_draft`, `OnlineDraft` (step, push, callback) | online draft | only with `rollout_draft_online` |
| `halo/trainers/grpo/online.py`, `environmental/trainer.py`, `environmental/async_rollouts.py` | pop `online_draft` kwarg, add its callback, push the head right after the policy push | online draft | only with `rollout_draft_online`; `None` otherwise |

## Online draft: what the 1x H100 check established, and two rules for G2

- Checked live (coordinator, `~/fast/online_check_out/`): under Model Runner V2 `get_draft_model()` returns the
  `Eagle3LlamaForCausalLM`; a perturb-then-restore draft push leaves the target byte-identical and restores acceptance
  exactly; `named_engine_tensors()` maps completely; online training leaves the policy's gradients bit-identical.
- G2's parity check compares prompt log-probs or weight checksums, never decoded tokens: verify numerics move with the
  acceptance pattern, so greedy text diverges even over an identical target.
- No decoding may run during a draft push: the drafter shares the target's embedding, which the session holds on meta
  until it closes. The push runs inside the policy sync's pause, which keeps it so.
- The head reads `rope_theta` and `partial_rotary_factor` at the top level or under `rope_parameters`, rotating only the
  first `head_dim * factor` channels (Qwen3.5 heads: theta 1e7, a quarter of 160).

## Online draft objective (after the 2-GPU proof)

The 2-GPU run passed every mechanical check, but the one-step objective at lr 1e-4 lowered acceptance at positions 2-3
(length 2.24 vs the frozen head's 2.45). The head now trains on EAGLE-3's test-time-training chain loss
(`draft_chain_loss`, `rollout_draft_ttt_steps`, default 3, weights 0.8^j, positions advancing by j, attention causal
over step 0 and diagonal over later steps, as `~/fast/draft_ft.py` and SpecForge do). The target is the policy's soft
distribution over the draft vocabulary where the forward computes logits, the sampled token elsewhere. New keys:
`rollout_draft_ttt_steps` (3) and `rollout_draft_anchor` (0 = off; a decoupled pull toward the starting head). The
default learning rate stays 1e-5.
