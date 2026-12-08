# Delta weight push for merged-LoRA syncs (vLLM 0.32)

Status: implemented behind `HALO_WEIGHT_SYNC_DELTA_PUSH` (default `off`), CPU-tested. No GPU run yet; the $1.50 smoke
is under "Smoke" below.

## Problem

Under `use_peft: true` with a merged full-weight push (`rollout_adapter_sync: false`), every sync pushes every
parameter of the merged model (`halo/trainers/grpo/rollout/weight_push.py`, `gather_and_send_weights`): the EP expert
gather, the engine-loaded buffers and every dense tensor, with the LoRA delta folded out of place into its target.
Only the LoRA targets change between steps. Measured `seconds_per_sync`: Gemma 4 26B-A4B about 1.00 s (17% of the
async step), gpt-oss-20b about 0.56 s, Muse Glimmer 30B about 0.88 s.

## Critical question: does vLLM 0.32 accept a partial update?

**Yes, per vLLM module, not per tensor.** A module that receives **none** of its tensors keeps them bit for bit. A
module that receives **some but not all** is rebuilt, and the tensors it did not receive come from uninitialized
storage. So a partial session is safe exactly when, for every engine module, it sends all of that module's sources or
none of them.

Evidence (vLLM 0.32.0 from `public.ecr.aws/whitecircle/halo:vllm-0.32.0`, paths under
`/usr/local/lib/python3.12/dist-packages/vllm/`):

1. The NCCL engine wraps each update in a layerwise reload over the whole model.
   `distributed/weight_transfer/nccl_engine.py:159-173`: `start_weight_update` calls
   `initialize_layerwise_reload(self.model)` and `finish_weight_update` calls `finalize_layerwise_reload`. Each
   received chunk goes to `self.model.load_weights` (`:212` packed, `:227` unpacked), so a session may carry any subset
   of names. Halo already sends one session as many chunks (`halo/weight_sync/clients/vllm.py`,
   `SESSION_OPEN_ENDPOINT`/`SESSION_CLOSE_ENDPOINT`).
2. The reload works per module (`torch.nn.Module`), counting only the module's **own** tensors.
   `model_executor/model_loader/reload/layerwise.py:101-114` loops over `model.modules()`, saves each module's live
   tensors as `info.kernel_tensors` (`:109`) and moves the module to the meta device (`:114`).
   `reload/utils.py:26-31` (`get_layer_params_buffers`) reads `layer._parameters` / `layer._buffers` without
   recursion, and `get_layer_size` (`:39`) sums them less `SKIP_LOAD_TENSORS`. `load_numel_total` is set from it
   (`layerwise.py:133`, `:177`).
3. A module whose count is met is processed at once (`layerwise.py:217`, `_layerwise_process`): it is materialized
   (`:354`), the buffered loads are replayed, and the result is copied into the saved kernel tensors (`:425`).
4. **A module that received nothing keeps its tensors.** `finalize_layerwise_processing`, `layerwise.py:256-267`:
   `if info.load_numel <= 0:` on a reload, `_place_kernel_tensors(layer, info)` re-registers the saved tensor objects
   themselves, with no copy. The only side effect is a `"%s: Failed to load weights"` warning (`:266`) for a module
   that has loadable tensors.
5. **A module that received part of its tensors is rebuilt from uninitialized storage.** `layerwise.py:271-275`
   (`Delayed processing`) runs `_layerwise_process`, whose `materialize_layer` allocates every meta tensor with
   `torch.empty_strided` (`reload/meta.py:49-61`, `:53`), replays only the loads it got, then copies the whole module
   over the live parameter (`layerwise.py:425`). That is the failure `agent-docs/infrastructure/rollout-servers.md`
   ("Partly loaded layers") documents for Ling's router bias and the reason `Gemma4Router` sits on Halo's skip list
   (`docker/vllm/patches/vllm_layerwise_reload_patch.py:37`).
6. Fused modules take several checkpoint names. Gemma 4 (`model_executor/models/gemma4.py:86-125`,
   `_gemma4_layer_weights_mapper`) stacks `self_attn.{q,k,v}_proj` into `self_attn.qkv_proj` (k_eq_v layers load
   k into both the K and V shards) and `mlp.{gate,up}_proj` into `mlp.gate_up_proj`. Muse Glimmer
   (`models/muse_glimmer.py:1430-1459`) does the same and maps `self_attn.gate_proj` onto its own
   `output_gate_proj`. gpt-oss's `qkv_proj` carries q/k/v weights and biases. So sending `q_proj` alone after a LoRA on
   q only would rebuild `qkv_proj` with K and V from garbage.
7. Experts are outside the reload: Halo's patch keeps `FusedMoE`, `RoutedExperts`, `OAIAttention` and `Gemma4Router`
   off the meta device and unwrapped (`vllm_layerwise_reload_patch.py:37`, `:57-66`). For those `can_load()` stays
   false and finalize resets them untouched (`layerwise.py:246-248`), so an update that sends no expert leaves them as
   they were.

Partial updates within a module are unsafe; whole-module updates are safe. Sending whole layers is not needed:
whole **blocks** (a decoder layer's `self_attn` or `mlp`) are enough.

The SGLang loader copies name by name with nothing to count (same doc section), so the rule also holds there, but the
flag was designed and tested against vLLM only.

## Design

`halo/weight_sync/delta_push.py` (plan and fingerprint), wired in `weight_push.py:sync_weights_to_client`.

- **Plan (structural, the same on every rank).** The changing dense tensors are the PEFT fold targets
  (`lora_fold_targets`) and any trainable parameter the push forwards. Each changing tensor names its block
  (`push_block`): under the first numeric path component (the layer index), the module directly below it
  (`model.language_model.layers.7.self_attn`); elsewhere the tensor's own module (`model.embed_tokens`). The delta
  sends **every** dense tensor in those blocks, so every engine module fed from a block gets all of its sources:
  q/k/v/o, their biases, q/k norms and gpt-oss's sinks ride together, and gate/up/down together. No plan (full push)
  when the flag is off, for an adapter sync (`fold_adapters=False`), for FP8 rollouts, when an EP layer has a
  trainable tensor (native expert LoRA), for trainable hand-sliced TP shards, when a changing tensor lies inside an EP
  layer (its engine-loaded buffers would be missing), when a reverse WeightConverter claims a sent name, or when the
  blocks cover every dense tensor (full fine-tuning).
- **First push is full; later pushes are deltas** only while the baseline holds. After each landed push, every rank
  records `(plan, fingerprints of the tensors the plan leaves out, transport token)`. A delta goes out only when, on
  every rank (one SUM all-reduce, `rank_consensus`), the plan is unchanged, the fingerprints match, and on the
  forwarding rank the sender's `delta_push_token()` is the one the last push landed over.
- **Transport token.** `WeightSyncClientBase.adopt_transport` stamps each formed transport with a process-wide serial;
  `delta_push_token()` is that serial (or `None` without a usable transport). A `WeightSyncGroup` answers with its
  leader's (each re-form adopts a new transport), a `WeightSyncPool` with every client's (a reconnect replaces the
  client). Any other sender answers `None` and always pushes in full. A token that changed **during** a delta push (a
  pool reconnected a restarted server and re-flushed the delta into an engine holding its launch weights) repeats the
  push in full at once.
- **Fingerprint guard.** Per left-out tensor (frozen parameters plus the buffers a family pushes), its local shard's
  dtype, shape and the sum of its raw int32 words mod 2^32: one read, no widened copy, one host transfer per device.
  Any change makes the push full and logs a warning. It is a guard; exactness comes from the frozen base.
- **Failure.** The baseline is dropped while a push is in flight, so a push that raises leaves the next one full.
- **Rank-uniform env.** `HALO_WEIGHT_SYNC_DELTA_PUSH` joins `rank_uniform_settings`, since it changes which gathers a
  rank runs.
- **Audit (`HALO_WEIGHT_SYNC_DELTA_PUSH=audit`).** After each delta, the engine scores a fixed 64-token row, the trainer
  pushes the same weights in full, the engine scores it again, and any difference raises on every rank. The log line
  carries both push times, so one smoke arm measures delta against full on the same server and step.

Size of the change: `delta_push.py` 96 lines (new); `weight_push.py` +175/-17 (the open/close moved into `_push_once`,
the plan, baseline and audit); clients/group/pool/update_stream +24; rank-uniform env +3. Tests: 288 lines.

## Exactness

Exact by construction for a LoRA policy: between pushes only the LoRA adapters train, the fold of every target is
re-sent with its whole block, and a module that receives nothing keeps the same tensor objects (point 4). The
first-push parity probe (`parity_probe_nats`) is unchanged, since the first push is full. The audit compares the
engine against itself (delta vs full of the same weights), so the bar is 0 exactly, not the trainer-vs-engine floor.

CPU tests (`tests/cpu/grpo/test_weight_sync_delta_push.py`, 20 test cases) drive real tiny Gemma 4 and gpt-oss EP models
under PEFT into a stand-in engine that applies vLLM's per-module rule (a fused `qkv_proj`/`gate_up_proj`, NaN for a
partly received module):

- the first push sends every tensor; the next one sends exactly the `self_attn` blocks, a superset of the tensors
  that moved; the engine then equals a full push of the same weights bit for bit (LoRA on q/v only still sends k/o);
- a delta gathers no expert;
- off by default, every push is full;
- a frozen tensor that moved, a new transport, a transport re-formed mid-push and a failed push each force a full push;
- the audit passes an exact delta and raises on a plan that leaves `k_proj` behind its `q_proj` (the engine's
  `qkv_proj` goes NaN), which is the failure point 5 describes;
- full fine-tuning plans no delta;
- the fingerprint sees a one-bit change, including through int32 wraparound.

## Expected savings

Bytes from the checkpoints' safetensors headers (bf16 as the trainer pushes it; gpt-oss's MXFP4 experts counted at
bf16), LoRA targets from each track's config:

| Track | LoRA targets | Full push | Delta push | Share | Tensors |
|---|---|--:|--:|--:|--:|
| opt-gemma: Gemma 4 26B-A4B | `q,k,v,o_proj` (attention only; experts and dense MLP frozen) | 51.6 GB | 2.22 GB | 4.3% | 175 of 1013 |
| opt-gpt-oss: gpt-oss-20b | `q,k,v,o_proj` (plus their biases and sinks ride) | 41.8 GB | 1.27 GB | 3.0% | 192 of 459 |
| opt-meta: Muse Glimmer 30B (dense) | language model `self_attn.{q,k,v,o}` and `mlp.{gate,up,down}` | 59.6 GB | 50.3 GB | 84.5% | 416 of 1436 |

Glimmer pays its attention `gate_proj` (same block) on top of the 47.5 GB of targets; it saves the embeddings, lm_head
and vision tower.

Expected `seconds_per_sync`, scaling the measured time by the bytes and keeping a fixed part (pause/resume, session
open/close, vLLM's whole-model meta round trip in `initialize_layerwise_reload` and finalize, about 0.1 s, to be
measured) plus the fingerprint read on the trainer GPU (about 10 ms for Gemma's 49 GB at H200 bandwidth):

| Track | Measured | Expected with the delta | Saving per step |
|---|--:|--:|--:|
| Gemma 4 26B-A4B | 1.00 s | 0.12-0.20 s | 0.8-0.9 s (about 14-15% of the async step) |
| gpt-oss-20b | 0.56 s | 0.10-0.15 s | 0.4-0.45 s |
| Muse Glimmer 30B | 0.88 s | 0.75-0.80 s | about 0.1 s |

Costs: one scalar all-reduce per push (none at one rank), the fingerprint read, and a vLLM log line per engine
module that received nothing (`Failed to load weights`, a warning per module per sync: several hundred lines per sync
on Gemma 4, layer norms, dense MLPs, embeddings and the vision tower). That warning is benign here. The
troubleshooting row about `RoutedExperts: Failed` is unaffected, as skipped classes never reach it.

## Smoke (proposed, not run)

One head arm on the opt-gemma harness: plain server (no drafter, faster start), the async-only recipe, 4 steps,
`HALO_WEIGHT_SYNC_DELTA_PUSH=audit` and `HALO_WEIGHT_SYNC_PARITY_PROBE=raise`. Each push after the first goes out as a
delta, then in full; the trainer logs `Delta weight-push audit: delta push X s (N dense tensors), full push Y s; ...
sit 0.0 from the full push's` and raises on any difference. The first push's parity probe is unchanged and must
still pass. Hard cap 9 minutes: worst case $1.50 at $10/h on h200x2 (the 2026-12-07 two-arm smoke spent about 1.6
min of setup and 5 min per arm).

```
CAP=9 bash research/g2-poc/hf_jobs.sh gemma delta        # DRY=1 runs the CPU gates without submitting
```

(setting `gemma_delta`, arm `async_delta_audit` in `research/g2-poc/kit/e2e_common.py`; the ROW line carries
`delta_audit`.) Pass: every audit line reads gap `0.0`, the run finishes, `parity_probe_nats` is near the 0.003 the
earlier smoke read. The delta and full push times per line give flag-on vs flag-off `seconds_per_sync` on the same
server. After that, the submission's run command would add `HALO_WEIGHT_SYNC_DELTA_PUSH=1` in front (the base commit
ignores the variable, so the same command still runs on it).
