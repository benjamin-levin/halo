"""G2 PoC kit (from ~/fast/online_e2e, the 2x H100 online-draft proof of 2026-12-02). What the online-draft E2E runs and how its CPU checks run, shared by the Modal path (../online_e2e.py) and the local
Docker path (local_probe.sh). Standard library only: it is imported locally, inside the Halo image without Modal,
and inside Modal's container.

    python3 e2e_common.py probe <head> <draft_lr>     # inside the image: every CPU check, report on stdout
    python3 e2e_common.py setup-venv                  # inside the image: build the vLLM venv once (idempotent)
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_VERSION = "0.32.0"
VENV = "/opt/vllm-venv"
VLLM_ENV = "/opt/halo/vllm_env.sh"
KIT = os.environ.get("G2_KIT", "/opt/online_e2e")
WORKSPACE = os.environ.get("G2_WORKSPACE", "/workspace")
# The model the kit's module-level MODEL / HEADS / server flags describe. qwen: Qwen3-4B (opt-hf, Modal, the default).
# ministral: opt-mistral (Modal; HF Jobs for the full fine-tune settings); its settings carry their own model, so it
# changes no module default. gptoss, glimmer,
# gemma: opt-gpt-oss, opt-meta, opt-gemma (HF Jobs, ../hfjob_run.py, which sets it from the setting's prefix).
TARGETS = ("qwen", "ministral", "gptoss", "glimmer", "gemma")
TARGET = os.environ.get("G2_TARGET", "qwen")
if TARGET not in TARGETS:
    raise ValueError(f"G2_TARGET={TARGET!r} is not one of {TARGETS}")
CONFIG = f"{KIT}/qwen3-4b-online-grpo-1gpu.yaml"

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"  # the revision the kit's qwen3-4b rows pin
HEADS = {
    # Trained on Qwen3-4B-Instruct-2507 itself: the realistic case (a usable public head for the served policy).
    "taobao": ("taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3", "75313dfbc1b77b356c9315e6533d5b05a523dc34"),
    # Trained on the original (hybrid-thinking) Qwen3-4B: a mismatched start, so online training has more to fix.
    "angelslim": ("AngelSlim/Qwen3-4B_eagle3", "fd331e59626c8e95c392381a16ee59d518727fbb"),
    # Our task-trained head (not public): a directory on the private Modal volume (no revision). Never published.
    "full1": ("/cache/heads/head-full1", None),
    # opt-mistral: the public economize EAGLE-3 head of Ministral-3-8B-Instruct-2512, renamed to vLLM's layout on the
    # container's /tmp by scripts/benchmarks/rollout_draft/convert_economize_eagle3.py (pinned revision; values unchanged), so no writable /cache is assumed.
    "econ": ("/tmp/halo-heads/econ-ministral8b", None),
    # opt-gpt-oss on Modal (the gptoss_full* settings carry their own model, so the default target serves them): the
    # public EAGLE-3 head of gpt-oss-20b, the same pin as the gptoss target's.
    "zhuyksir": ("zhuyksir/EAGLE3-gpt-oss-20b-bf16", "0f48def8c7b633b5459745c4b11581bcdd8a4b51"),
}
DRAFT_TOKENS = 3
DRAFT_METHOD = "eagle3"
PORT = 8000
SERVER_ARGS = ["--gpu-memory-utilization", "0.85", "--max-model-len", "2048"]
if TARGET == "gptoss":
    # opt-gpt-oss: gpt-oss-20b (BF16 mirror) + the public EAGLE-3 head G1 measured (1.129x, acceptance 1.93). The task
    # keeps the reference row's prompt (256) + completion (1024) budget, so the server holds 1280 plus margin.
    MODEL = "unsloth/gpt-oss-20b-BF16"
    MODEL_REV = "cc89b3e7fd423253264883a80a4fa5abc619649f"
    HEADS = {"zhuyksir": ("zhuyksir/EAGLE3-gpt-oss-20b-bf16", "0f48def8c7b633b5459745c4b11581bcdd8a4b51")}
    SERVER_ARGS = ["--gpu-memory-utilization", "0.85", "--max-model-len", "2048"]
elif TARGET == "glimmer":
    # opt-meta: Muse Glimmer 30B + the release's own DFlash drafter (a block drafter, one chain of at most 15 tokens;
    # vLLM 0.32.0 maps MuseGlimmerAssistantModel to dflash natively). The server serves the recipe's chat template and
    # parsers (agent-docs/models/muse-glimmer.md, Rollout engines); --max-model-len stays last (server_cmd rewrites it).
    MODEL = "meta-models/Muse-Glimmer-30B"
    MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
    HEADS = {"assistant": ("meta-models/Muse-Glimmer-30B-assistant", "c676cce91658f9568aaf264a416211e2782735b7")}
    DRAFT_METHOD = "dflash"
    DRAFT_TOKENS = 15
    SERVER_ARGS = ["--gpu-memory-utilization", "0.85", "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer",
                   "--reasoning-parser", "muse_glimmer", "--chat-template",
                   f"{WORKSPACE}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
                   "--max-model-len", "2048"]
elif TARGET == "gemma":
    # opt-gemma: Gemma 4 26B-A4B-it and Google's released MTP drafter for it (vLLM 0.32.0's gemma4_mtp proposer). The
    # task keeps the gpt-oss track's prompt (256) + completion (1024) budget. The trainer renders the prompts with the
    # pinned effort template, so the server carries the same file (the engine probe compares what each renders).
    MODEL = "google/gemma-4-26B-A4B-it"
    MODEL_REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    HEADS = {"assistant": ("google/gemma-4-26B-A4B-it-assistant", "6e5aaaf4c42b98394530b8fda2e95cadd65c151c")}
    DRAFT_METHOD = "mtp"
    SERVER_ARGS = ["--gpu-memory-utilization", "0.85",
                   "--chat-template", f"{WORKSPACE}/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
                   "--max-model-len", "2048"]
# CUDA-graph capture sizes of the headline servers (vLLM 0.32.0 captures 51 sizes up to 512 tokens by default, twice: a
# memory-profiling pass, then the real one, ~21 s of the start). A launch holds 16 completions (4 prompts x 4), so a
# plain decode step is <= 16 tokens and a drafting one (DRAFT_TOKENS + 1 per request) <= 16 x that; the same list captures
# the drafter's graphs. MRV2 rounds a size up to a multiple of the query length for the uniform decode graphs.
# vLLM's default --max-num-seqs; the list reaches 512 tokens so the opening prefill and mixed steps stay graphed too.
GRAPH_QUERY = DRAFT_TOKENS + 1
GRAPH_SIZES = (tuple(sorted({1, 2, 4, 8, 16} | {GRAPH_QUERY * n for n in range(1, 33)})) if GRAPH_QUERY > 4
               else (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 128, 256, 512))
GRAPHS = {"max_num_seqs": None, "sizes": GRAPH_SIZES}
# Arms: plain (no draft), frozen (the public head, never pushed), online (the head trained off the critical path,
# rollout_draft_overlap, and pushed after each policy push), online_inline (trained inside the loss forward, as the
# 2026-12-04 drift run did).
ARMS = ("plain", "frozen", "online", "online_inline")
ARM_ORDER = ("plain", "frozen", "online")
STEPS = 10  # the base yaml's max_steps; a setting overrides it (setting_config_text)

# Settings of the G2 PoC. step_s: the slowest arm's step wall, for the estimate; cap_min: the hard timeout.
#   ref    the recipe's lr, 20 steps, 3 rotated rounds: samples/s with a noise band (GSM8K)
#   drift  lr x10, 30 steps, 1 round (ran 2026-12-04: reward ~0.9, frozen decayed only ~3%)
#   combo  DAPO-Math (reward well below 1, so most groups carry a gradient) at lr 1e-5, 20 steps, 3 rotated rounds
#          of plain / frozen / online (overlap): drift and repeats in one job, worst case under $10
GSM8K = {}
GSM8K_256 = {"max_completion_length": 256}
GSM8K_384 = {"max_completion_length": 384}
# DAPO prompts run longer than GSM8K's: 512 prompt tokens (left-truncated past that), 512 completion as before.
DAPO = {"dataset": "open-r1/DAPO-Math-17k-Processed:en", "prompt_field": "prompt", "answer_field": "solution",
        "max_prompt_length": 512}
SETTINGS = {
    "ref": {"policy_lr": 1e-6, "steps": 20, "rounds": 3, "arms": ("plain", "frozen", "online_inline"),
            "data": GSM8K, "step_s": 3.0, "cap_min": 60},
    "drift": {"policy_lr": 1e-5, "steps": 30, "rounds": 1, "arms": ("plain", "frozen", "online_inline"),
              "data": GSM8K, "step_s": 3.0, "cap_min": 30},
    "combo": {"policy_lr": 1e-5, "steps": 20, "rounds": 3, "arms": ("plain", "frozen", "online"),
              "data": DAPO, "step_s": 5.0, "cap_min": 60},
    # The combo's missing evidence only (2026-12-04 combo: plain x3 and frozen x3 complete, online x3 stopped at step
    # 19 by an OOM in the old overlap path): online x3 on the fixed path, and one frozen launch as this container's
    # speed control against the earlier job's frozen arms. Rounds 4-6 so the tags merge with the earlier result.
    # Ben's pick for the G2 evidence (2026-12-04): GSM8K with completions capped at 256 tokens. The policy's own
    # GSM8K answers average ~270 tokens, so about half clip at first: reward starts well below the uncapped ~0.9 and
    # groups carry a gradient, and the policy has a concrete thing to learn (finish within 256 tokens), which moves
    # its distribution. lr 1e-5: the 12-04 GSM8K drift run at 1e-5 already shifted lengths strongly over 30 steps
    # with no collapse; 2e-5 risks collapse in a full 4B fine-tune. 30 steps. One container, rotated:
    # plain x1 (speed baseline), frozen x3 and online (overlap) x3 for the slope and rate comparison.
    "gsm_combo": {"policy_lr": 1e-5, "steps": 30, "rounds": 3, "arms": ("plain", "frozen", "online"),
                  "sequence": (("frozen", 1), ("online", 1), ("plain", 1), ("online", 2), ("frozen", 2),
                               ("frozen", 3), ("online", 3)),
                  "data": GSM8K_256, "step_s": 2.5, "cap_min": 50},
    # "go g2 stable" (Ben, 2026-12-04): gsm_combo was unstable at lr 1e-5 / 256 tokens (runs collapsed into clipped
    # output), so: lr 5e-6, completions capped at 384, 30 steps; plain, frozen and online (overlap, push every step)
    # x3 each, rotated, so the rates and the logprob-gap check have three runs a side.
    "gsm_stable": {"policy_lr": 5e-6, "steps": 30, "rounds": 3, "arms": ("plain", "frozen", "online"),
                   "data": GSM8K_384, "step_s": 3.0, "cap_min": 60},
    # "go replay" (Ben, 2026-12-04): online vs frozen decode speed on fixed policy snapshots. One online training pass
    # as gsm_stable's (policy checkpoints and online-head snapshots at steps 15 and 30), then, in the same container,
    # each snapshot served on one H100 with no draft / the frozen head / the online head over the same fixed GSM8K
    # test prompts (kit/replay.py). No-draft baselines at steps 0 and 30 only, to keep the worst case under $5.
    "replay": {"policy_lr": 5e-6, "steps": 30, "rounds": 1, "arms": ("online",), "sequence": (("online", 1),),
               "data": {**GSM8K_384, "save_strategy": "steps", "save_steps": 15, "save_only_model": "true"},
               "snapshot_steps": (15, 30), "replay_plain_steps": (0, 30), "step_s": 3.0, "cap_min": 30},
    "combo_fill": {"policy_lr": 1e-5, "steps": 20, "rounds": 1, "arms": ("online", "frozen"),
                   "sequence": (("online", 4), ("online", 5), ("frozen", 4), ("online", 6)),
                   "data": DAPO, "step_s": 3.0, "cap_min": 30},  # combo arms took 3.1-5.2 min
}
# The submission's measured command (competition/submission.yaml run.command): one config whose keys the base commit
# declares, so the same launch line runs on both trees (the base tree gets the file copied in, unchanged). The head
# drafts only through HALO_ROLLOUT_DRAFT (the base ignores it) and against a drafting server. Arms of the entry
# setting: plain = base tree + plain server, frozen = base tree + drafting server (vLLM drafts with the public head,
# nothing trains or pushes it), online = head tree + drafting server + HALO_ROLLOUT_DRAFT.
BASE = os.environ.get("G2_BASE", "/base")
ENTRY_CONFIG = "scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo.yaml"
ENTRY_DRAFT = "scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml"
# "go drift proof" (Ben, 2026-12-04): one long online run on a task the policy really learns, then the replay at
# snapshots every 40 steps. GSM8K under a 192-token answer budget: the release answers GSM8K in ~270-330 tokens, so
# at 192 most completions clip and reward starts low (~0.2-0.3); the policy has to learn to reason concisely, which
# climbs reward over many steps and moves its token distribution away from what the public head was trained on.
# Dataset and reward are the shipped GSM8K + strict-boxed accuracy. lr 3e-6 for 200 steps: 4x gsm_stable's lr x
# steps, below the 5e-6 at which a 30-step arm collapsed once. The entry's draft: overlap + push every 2.
GSM8K_192 = {"max_completion_length": 192}
SETTINGS["drift_proof"] = {
    "policy_lr": 3e-6, "steps": 200, "rounds": 1, "arms": ("online",), "sequence": (("online", 1),),
    "data": {**GSM8K_192, "save_strategy": "steps", "save_steps": 40, "save_only_model": "true"},
    "draft_extra": ("--rollout_draft_push_every=2",), "push_every": 2,
    "snapshot_steps": (40, 80, 120, 160, 200), "replay_plain_steps": (0, 200), "step_s": 2.0, "cap_min": 55}
# "rerun clean" (Ben, 2026-12-04): drift_proof found a reward hack (answer, then "wait wait ..." to the cap: the
# reward read only the last \boxed{}, nothing priced the length, beta 0). Closed with Halo/TRL options only:
#  - beta 0.04, a KL anchor to the release: GRPO's customary value (DeepSeekMath, TRL's former default); it holds the
#    policy near the release's language (no degenerate token loops) while 200 steps at lr 3e-6 still move it.
#  - mask_truncated_completions: a completion that hits the cap without its end token leaves the loss, so padding
#    to the cap is never reinforced.
#  - a format term (weight 0.5) that pays only when the last line holds the \boxed{} answer with at most 30
#    characters after it, so trailing filler forfeits a third of the reward.
# 160-token budget (the release answers in ~270-330): most completions clip at first, so accuracy starts well below
# drift_proof's 0.61 and climbs as the policy learns to finish within budget.
CLEAN_REWARDS = ("[{source: accuracy}, {source: format, name: ends_with_answer, weight: 0.5, "
                 "pattern: '\\\\boxed\\{[^\\n]*\\}[^\\n]{0,30}\\Z'}]")
SETTINGS["drift_clean"] = {
    **SETTINGS["drift_proof"],
    "data": {"max_completion_length": 160, "save_strategy": "steps", "save_steps": 40, "save_only_model": "true",
             "beta": 0.04, "mask_truncated_completions": "true", "rewards": CLEAN_REWARDS},
    # Live frozen arm after the online arm and its replay, for in-run decay (no snapshots, no saves).
    "arms": ("online", "frozen"), "sequence": (("online", 1), ("frozen", 1)), "step_s": 2.2, "cap_min": 60}
# "long-document drift proof" (2026-12-05, prepared, not launched): grounded QA over long documents with a verbatim
# citation (kit/longdoc_data.py, halo/rewards/graders/citation.py). SQuAD questions hidden among distractor paragraphs
# at 4K / 8K / 16K tokens for training; replay on held-out documents at 4K / 16K / 32K. The release answers in prose;
# the reward wants "Answer: ..." then "Evidence: [Pk] \"<verbatim span>\"" as the last two lines, so RL changes both
# the template and how much is copied verbatim from deep context. Guards from drift_clean: beta 0.04, truncated
# completions masked, nothing after the evidence line pays. 32K is replay-only: one trainer H100 holds the policy, its
# AdamW state and the KL reference (~58 GB) and cannot also hold 2 x 32K-token rows of activations.
LONGDOC_DIR = "/cache/longdoc/v1"
LONGDOC_SYSTEM = (
    "Answer the question using the document. End your reply with exactly these two lines:\n"
    "Answer: <short answer>\n"
    'Evidence: [P<n>] "<a short span copied word for word from paragraph P<n> that contains the answer>"'
)
SETTINGS["longdoc"] = {
    "policy_lr": 5e-6, "steps": 48, "rounds": 1, "arms": ("online",), "sequence": (("online", 1),),
    "data": {"dataset": f"{LONGDOC_DIR}/train.jsonl", "prompt_field": "prompt", "answer_field": "answer",
             "system_prompt": json.dumps(LONGDOC_SYSTEM), "rewards": "[{source: citation}]",
             "max_prompt_length": 16896, "max_completion_length": 192, "beta": 0.04,
             "mask_truncated_completions": "true", "per_device_train_batch_size": 2,
             "gradient_accumulation_steps": 8, "save_strategy": "steps", "save_steps": 16, "save_only_model": "true"},
    "draft_extra": ("--rollout_draft_push_every=2",), "push_every": 2, "draft_window": 2048,
    "snapshot_steps": (16, 32, 48), "replay_plain_steps": (0, 48),
    "longdoc": {"dir": LONGDOC_DIR, "train_per_bucket": 88, "replay_per_bucket": 16},
    "replay_sets": ((4096, 4), (16384, 4), (32768, 4)), "replay_system": LONGDOC_SYSTEM,
    "server_max_len": 17408, "replay_max_len": 33792, "replay_launch_min": 4.5,
    "step_s": 18.0, "cap_min": 60}
# "go clean speed" (Ben, 2026-12-05): replay-only on ONE H100 over the longdoc run's snapshots, decode timed with
# no prefill beside it (kit/clean_replay.py; prefix caching on, prefill pass then timed pass; automatic fallback to
# batch-1 sequential decode if the draft refuses prefix caching or the cache does not hit). Sets: (bucket, rounds,
# prompts per round x 4 samples): 16 sequences at 4K and 16K, 8 at 32K so every sequence's KV fits at once.
SETTINGS["clean_speed"] = {
    "replay_only": True, "gpus": 1, "head": "taobao",
    "replay_source": "/cache/g2_poc/longdoc-20261205-054707/online-r1",
    "snapshot_steps": (16, 32, 48), "replay_plain_steps": (0, 48), "longdoc": {"dir": LONGDOC_DIR},
    "replay_sets": ((4096, 4, 4), (16384, 4, 4), (32768, 6, 2)), "replay_system": LONGDOC_SYSTEM,
    "replay_max_len": 33792, "max_tokens": 192, "launch_min": 3.7, "cap_min": 50}
SETTINGS["entry"] = {"policy_lr": 1e-6, "steps": 20, "rounds": 3, "arms": ("plain", "online", "frozen"),
                     "data": {}, "entry": True, "push_every": 2, "step_s": 2.5, "cap_min": 55}
# The cheapest clean answer to "online (threaded launch, push every 2) vs frozen": the two drafting arms only, x3.
SETTINGS["entry_fix"] = {**SETTINGS["entry"], "arms": ("online", "frozen"), "cap_min": 30}
# The submission-grade measurement: every arm x5 (the kit's rerun advice where launches scatter).
SETTINGS["entry_full"] = {**SETTINGS["entry"], "rounds": 5, "cap_min": 60}  # fastmodal caps at 60
# Long completions (prepared 2026-12-06, not run): DAPO-Math, completions up to 2048 tokens, push every 4, so the online
# head's acceptance gain is a larger share of a step. Its own config pair (the base tree needs the config copied in
# like the entry's); the server holds prompt + completion (4096). Estimated warm step: plain ~14.7 s, frozen ~10.4 s,
# online ~9.8 s; launch overhead ~130 s (DAPO combo, warm cache). Two drafting arms x5 ~50 min; the plain base apart.
LONG_CONFIG = "scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo-long.yaml"
LONG_DRAFT = "scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft-long.yaml"
SETTINGS["entry_long"] = {**SETTINGS["entry"], "steps": 14, "rounds": 5, "arms": ("online", "frozen"),
                          "entry_config": LONG_CONFIG, "entry_draft": LONG_DRAFT, "push_every": 4,
                          "server_max_len": 4096, "overhead_s": 130, "step_s": 10.0, "cap_min": 60}
SETTINGS["entry_long_plain"] = {**SETTINGS["entry_long"], "arms": ("plain",), "step_s": 14.7, "cap_min": 45}
SETTINGS["entry_long_smoke"] = {**SETTINGS["entry_long"], "steps": 6, "rounds": 1, "cap_min": 25}
# One-step async smoke (2026-12-06, Ben's OK): the long setting for 5 steps (--max_steps override), the online arm with
# rollout_draft_prefetch first, then the synchronous online arm as its control, both on this tree. Worst case under $3.
LONG_DRAFT_ASYNC = "scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft-long-async.yaml"
SETTINGS["entry_long_async"] = {**SETTINGS["entry_long"], "steps": 5, "rounds": 1, "arms": ("async", "online"),
                                "sequence": (("async", 1), ("online", 1)), "max_steps_override": True,
                                "overhead_s": 180, "cap_min": 17}
# Headline and ablation (2026-12-07, Ben's "go"): one config file for every arm (max_steps 12, so the judges' 2+2 rerun
# fits 30 min), arms ABAB-interleaved. "arm_specs": per arm the tree it runs (base = the unchanged base commit, head =
# this checkout), the HALO_ROLLOUT_DRAFT file it reads (None: nothing trains the head), and the head its vLLM server
# drafts with (None: no speculation).
LONG12_CONFIG = "scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-grpo-long12.yaml"
_CFGS = "scripts/benchmarks/rollout_draft/configs"
ARM_SPECS = {
    "plain": {"tree": "base", "draft": None, "server": None},
    "frozen_public": {"tree": "base", "draft": None, "server": "taobao"},
    "online_public": {"tree": "head", "draft": LONG_DRAFT, "server": "taobao"},
    "online_custom_sync": {"tree": "head", "draft": f"{_CFGS}/qwen3-4b-online-draft-long12-custom-sync.yaml", "server": "full1"},
    "online_custom_async": {"tree": "head", "draft": f"{_CFGS}/qwen3-4b-online-draft-long12-custom-async.yaml", "server": "full1"},
    # vLLM 0.32's adaptive verification on the online_custom_async arm: up to 5 drafted tokens, the verified length
    # chosen per request and step; the verify-cost table is profiled at the rollouts' context length.
    "online_custom_adaptive": {"tree": "head", "draft": f"{_CFGS}/qwen3-4b-online-draft-long12-custom-adaptive.yaml",
                               "server": "full1",
                               "spec_extra": {"num_speculative_tokens": 5, "enable_adaptive_verification": True},
                               "server_env": {"VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": "2048"}},
    # Fixed k=4 on the online_custom_async arm (adaptive k_max=5 lost 6.5%: acceptance falls to 0.35 at position 4).
    "online_custom_async_k4": {"tree": "head", "draft": f"{_CFGS}/qwen3-4b-online-draft-long12-custom-async-k4.yaml",
                               "server": "full1", "spec_extra": {"num_speculative_tokens": 4}},
}
_LONG12 = {**SETTINGS["entry_long"], "steps": 12, "entry_config": LONG12_CONFIG, "arm_specs": ARM_SPECS,
           "overhead_s": 125, "cap_min": 55, "head": "taobao"}
_LONG12["server_graphs"] = GRAPHS
_LONG12["persist_cache"] = "shared"  # our own harness only: repeat launches skip torch.compile (the judges' rerun is cold)
SETTINGS["headline"] = {**_LONG12, "arms": ("plain", "online_custom_async"), "rounds": 5, "step_s": 10.2,
                        "sequence": tuple((a, r) for r in range(1, 6) for a in ("plain", "online_custom_async")),
                        "judge_pairs": (("plain", "online_custom_async"),)}
SETTINGS["ablation"] = {**_LONG12, "arms": ("frozen_public", "online_public", "online_custom_sync"), "rounds": 4,
                        "step_s": 9.5,
                        "judge_pairs": (("frozen_public", "online_public"), ("online_public", "online_custom_sync"))}
# Adaptive verification vs today's fixed k=3 (2026-12-09, Ben's "go"): both arms our online head with the async
# prefetch, 3 interleaved launches a side, judged with k=3 as base. Kept only if faster with all four checks passing.
SETTINGS["adaptive"] = {**_LONG12, "arms": ("online_custom_async", "online_custom_adaptive"), "rounds": 3, "step_s": 10.2,
                        "sequence": tuple((a, r) for r in range(1, 4) for a in ("online_custom_async", "online_custom_adaptive")),
                        "cap_min": 40, "judge_pairs": (("online_custom_async", "online_custom_adaptive"),)}
# Fixed k=4 vs the shipped k=3 (2026-12-09, Ben's "go"): both our online head with the async prefetch, 3 interleaved
# launches a side, judged with k=3 as base. Kept only if faster with all four checks passing.
SETTINGS["k4"] = {**_LONG12, "arms": ("online_custom_async", "online_custom_async_k4"), "rounds": 3, "step_s": 10.2,
                  "sequence": tuple((a, r) for r in range(1, 4) for a in ("online_custom_async", "online_custom_async_k4")),
                  "cap_min": 40, "judge_pairs": (("online_custom_async", "online_custom_async_k4"),)}
# Startup check (2026-12-07, Ben's OK): the headline's plain and head launches with the concurrent trainer start and the
# short CUDA-graph list, each cold (its own cache dir on the volume), then plain again on plain's cache (warm). Worst case
# under $4 at the hard timeout.
SETTINGS["startup_check"] = {**_LONG12, "arms": ("plain", "online_custom_async"), "rounds": 1, "step_s": 10.2,
                             "sequence": (("plain", 1), ("online_custom_async", 1), ("plain", 2)),
                             "persist_cache": "per_arm", "persist_cache_key": "startup-check-1207", "cap_min": 24,
                             "judge_pairs": (("plain", "online_custom_async"),)}
# opt-mistral (2026-12-07): the same headline/ablation design on Ministral-3-8B-Instruct-2512, LoRA, one config file for
# every arm. The server takes the release's HF files (config.json route, the trainer's tokenizer and template); the
# llama-4 query scale starts at 16,384 positions, past the 4,096 window. The public head is converted on the volume
# before the first arm.
MINISTRAL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MINISTRAL_REV = "fb3313d27dd71163eb24636a1845883489b542f2"
MINISTRAL_SERVER = ("--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf")
MINISTRAL_CONFIG = f"{_CFGS}/ministral3-8b-online-grpo-lora12.yaml"
CONVERT_HEADS = {"econ": "scripts/benchmarks/rollout_draft/convert_economize_eagle3.py"}
MINISTRAL_SPECS = {
    "plain": {"tree": "base", "draft": None, "server": None},
    "frozen_econ": {"tree": "base", "draft": None, "server": "econ"},
    "online_sync": {"tree": "head", "draft": f"{_CFGS}/ministral3-8b-draft-econ-online-sync.yaml", "server": "econ"},
    "online_async": {"tree": "head", "draft": f"{_CFGS}/ministral3-8b-draft-econ-online-async.yaml", "server": "econ"},
    "online_r25": {"tree": "head", "draft": f"{_CFGS}/ministral3-8b-draft-econ-online-r25.yaml", "server": "econ"},
}
_MINISTRAL = {**_LONG12, "entry_config": MINISTRAL_CONFIG, "arm_specs": MINISTRAL_SPECS, "head": "econ",
              "model": MINISTRAL, "model_rev": MINISTRAL_REV, "server_extra": MINISTRAL_SERVER,
              "convert_heads": ("econ",), "overhead_s": 220, "step_s": 16.0}
SETTINGS["ministral_smoke"] = {**_MINISTRAL, "steps": 4, "max_steps_override": True, "rounds": 1,
                               "arms": ("online_async", "plain"), "sequence": (("online_async", 1), ("plain", 1)),
                               "cap_min": 25}
SETTINGS["ministral_headline"] = {
    **_MINISTRAL, "arms": ("plain", "online_async"), "rounds": 3,
    "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "online_async")),
    "judge_pairs": (("plain", "online_async"),), "cap_min": 54}
SETTINGS["ministral_ablation"] = {
    **_MINISTRAL, "arms": ("frozen_econ", "online_sync"), "rounds": 3,
    "sequence": tuple((a, r) for r in range(1, 4) for a in ("frozen_econ", "online_sync")),
    "judge_pairs": (("frozen_econ", "online_sync"),)}
# opt-mistral full fine-tune (2026-12-09; the organizers take no LoRA row as main where a full config exists): the LoRA
# row's workload with every weight trained (use_peft false, lr 1e-6), on HF Jobs h200x2 (GPU 0 the vLLM server, GPU 1
# the trainer; hfjob_run.py), as an 80 GB H100 cannot hold the async arm's full fine-tune. Same arms, head and server
# flags as the LoRA settings; one config for every arm. step_s / overhead_s are estimates until the smoke measures them
# (plain: the LoRA row's 15.6 s rollout, ~1.4x faster on H200, plus its ~7 s of training +1/3 for the weight gradients).
MINISTRAL_FULL_CONFIG = f"{_CFGS}/ministral3-8b-online-grpo-full12.yaml"
_MFULL = {**_MINISTRAL, "entry_config": MINISTRAL_FULL_CONFIG, "persist_cache": None, "overhead_s": 240, "step_s": 25.0}
# The async arm first: it holds the most (behaviour copy + online head). Two cold launches need ~11 min of the 15-min
# cap's ~11 min budget, so the time gate may skip the plain launch; CAP=20 runs both.
SETTINGS["ministral_fullsmoke"] = {**_MFULL, "steps": 4, "max_steps_override": True, "rounds": 1,
                                   "arms": ("online_async", "plain"), "sequence": (("online_async", 1), ("plain", 1)),
                                   "overhead_s": 200, "step_s": 20.0, "cap_min": 15, "judge_pairs": ()}
SETTINGS["ministral_fullheadline"] = {**_MFULL, "steps": 12, "rounds": 3, "arms": ("plain", "online_async"),
                                      "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "online_async")),
                                      "cap_min": 55, "judge_pairs": (("plain", "online_async"),)}
SETTINGS["ministral_fullsync"] = {**SETTINGS["ministral_fullheadline"], "arms": ("plain", "online_sync"),
                                  "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "online_sync")),
                                  "judge_pairs": (("plain", "online_sync"),)}
# Async ratio 0.25 (2026-12-12): a quarter of the rounds one step stale, the rest on-policy; same 3+3 shape as fullsync.
SETTINGS["ministral_fullratio"] = {**SETTINGS["ministral_fullheadline"], "arms": ("plain", "online_r25"),
                                   "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "online_r25")),
                                   "judge_pairs": (("plain", "online_r25"),)}
# opt-gpt-oss (HF Jobs h200x2: GPU 0 the vLLM server, GPU 1 the LoRA trainer; hfjob_run.py). One config for every arm.
GPTOSS_CONFIG = f"{_CFGS}/gptoss-20b-online-grpo-lora12.yaml"
GPTOSS_ARM_SPECS = {
    "plain": {"tree": "base", "draft": None, "server": None},
    "frozen_public": {"tree": "base", "draft": None, "server": "zhuyksir"},
    "online_public_sync": {"tree": "head", "draft": f"{_CFGS}/gptoss-20b-online-draft-sync.yaml", "server": "zhuyksir"},
    "online_public_async": {"tree": "head", "draft": f"{_CFGS}/gptoss-20b-online-draft-async.yaml", "server": "zhuyksir"},
}
# step_s / overhead_s are placeholders until the smoke measures them (arm_minutes gates which arms still fit).
_GPT = {**SETTINGS["entry_long"], "entry_config": GPTOSS_CONFIG, "arm_specs": GPTOSS_ARM_SPECS, "head": "zhuyksir",
        "policy_lr": 1e-5, "server_max_len": 2048, "overhead_s": 270, "step_s": 8.0, "push_every": 2,
        "server_graphs": GRAPHS}  # smoke 2026-12-07: server ready 120-170 s, a warm step 6.5 s (async) / 9.5 s (plain)
SETTINGS["gptoss_smoke"] = {**_GPT, "steps": 4, "rounds": 1, "arms": ("online_public_async", "plain"),
                            "sequence": (("online_public_async", 1), ("plain", 1)), "max_steps_override": True,
                            "cap_min": 25, "judge_pairs": ()}
SETTINGS["gptoss_headline"] = {**_GPT, "steps": 12, "rounds": 4, "arms": ("plain", "online_public_async"),
                               "sequence": tuple((a, r) for r in range(1, 5) for a in ("plain", "online_public_async")),
                               "cap_min": 55, "judge_pairs": (("plain", "online_public_async"),)}
SETTINGS["gptoss_ablation"] = {**_GPT, "steps": 12, "rounds": 3, "arms": ("frozen_public", "online_public_sync", "online_public_async"),
                               "sequence": tuple((a, r) for r in range(1, 4) for a in ("frozen_public", "online_public_sync", "online_public_async")),
                               "cap_min": 55, "judge_pairs": (("frozen_public", "online_public_sync"), ("online_public_sync", "online_public_async"))}
# opt-meta (HF Jobs h200x2: GPU 0 the vLLM server, GPU 1 the LoRA trainer; hfjob_run.py). One config for every arm.
GLIMMER_CONFIG = f"{_CFGS}/glimmer-30b-online-grpo-lora10.yaml"  # was lora8 (16/step, 8 steps)
GLIMMER_ARM_SPECS = {
    "plain": {"tree": "base", "draft": None, "server": None},
    "dflash_sync": {"tree": "base", "draft": None, "server": "assistant"},
    "dflash_async": {"tree": "head", "draft": f"{_CFGS}/glimmer-30b-draft-async.yaml", "server": "assistant"},
    "async_only": {"tree": "head", "draft": f"{_CFGS}/glimmer-30b-async-only.yaml", "server": None},
}
# step_s / overhead_s are placeholders until the smoke measures them.
_GLM = {**SETTINGS["entry_long"], "entry_config": GLIMMER_CONFIG, "arm_specs": GLIMMER_ARM_SPECS, "head": "assistant",
        "policy_lr": 1e-5, "server_max_len": 2048, "overhead_s": 400, "step_s": 20.0, "push_every": 1,
        "server_graphs": GRAPHS}
SETTINGS["glimmer_smoke"] = {**_GLM, "steps": 4, "rounds": 1, "arms": ("dflash_async", "plain"),
                             "sequence": (("dflash_async", 1), ("plain", 1)), "max_steps_override": True,
                             "cap_min": 30, "judge_pairs": ()}
SETTINGS["glimmer_headline"] = {**_GLM, "steps": 8, "rounds": 3, "arms": ("plain", "dflash_async"),
                                "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "dflash_async")),
                                "cap_min": 55, "judge_pairs": (("plain", "dflash_async"),)}
SETTINGS["glimmer_ablation"] = {**_GLM, "steps": 8, "rounds": 3, "arms": ("dflash_sync", "async_only", "dflash_async"),
                                "sequence": tuple((a, r) for r in range(1, 4) for a in ("dflash_sync", "async_only", "dflash_async")),
                                "cap_min": 55, "judge_pairs": (("dflash_sync", "dflash_async"),)}
# Rerun (2026-12-08, Ben's "meta both"): 24 completions a step and 10 steps (192 measured samples, 2x the first headline's
# 96) in the config's own max_steps; two self-contained judged pairs, 3 interleaved launches a side, cap 59 min ($9.83).
SETTINGS["glimmer_headline2"] = {**_GLM, "steps": 10, "rounds": 3, "arms": ("plain", "dflash_async"), "step_s": 30.0,
                                 "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "dflash_async")),
                                 "cap_min": 59, "judge_pairs": (("plain", "dflash_async"),)}
SETTINGS["glimmer_sync"] = {**SETTINGS["glimmer_headline2"], "arms": ("plain", "dflash_sync"),
                            "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "dflash_sync")),
                            "judge_pairs": (("plain", "dflash_sync"),)}
# opt-meta full fine-tune (HF Jobs h200x8: GPU 0 the vLLM server, GPUs 1-7 the FSDP2 trainer). Same arms as the LoRA
# headline on the full config; expandable segments on both sides (the family's full recipes launch with it).
GLIMMER_FULL_CONFIG = f"{_CFGS}/glimmer-30b-online-grpo-full10.yaml"
_GALLOC = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
GLIMMER_FULL_SPECS = {
    "plain": {**GLIMMER_ARM_SPECS["plain"], "env": _GALLOC},
    "dflash_async": {**GLIMMER_ARM_SPECS["dflash_async"], "env": {**_GALLOC, "HALO_MEM_LOG": "1"}},
    "dflash_auto": {**GLIMMER_ARM_SPECS["dflash_async"], "draft": f"{_CFGS}/glimmer-30b-draft-auto-ratio.yaml",
                    "env": {**_GALLOC, "HALO_MEM_LOG": "1"}},
}
_GLMFULL = {**_GLM, "entry_config": GLIMMER_FULL_CONFIG, "arm_specs": GLIMMER_FULL_SPECS, "policy_lr": 1e-6,
            "trainer_gpus": 7, "overhead_s": 480, "step_s": 30.0}
# Head arm first in each round, so an out-of-memory shows in the first launch (~6 min) and stops the job early.
SETTINGS["glimmer_fullsmoke"] = {**_GLMFULL, "steps": 4, "rounds": 1, "arms": ("dflash_async", "plain"),
                                 "sequence": (("dflash_async", 1), ("plain", 1)), "max_steps_override": True,
                                 "cap_min": 20, "judge_pairs": ()}
# Head-only: three auto-ratio launches, judged afterwards against glimmer_fullheadline's three plain launches
# (results/glimmer-fullheadline, same config, base tree and 8xH200 shape).
SETTINGS["glimmer_fullauto"] = {**_GLMFULL, "steps": 10, "rounds": 3, "arms": ("dflash_auto",),
                                "sequence": tuple(("dflash_auto", r) for r in range(1, 4)), "cap_min": 30, "judge_pairs": ()}
# Dev 1+1 workloads (Dec 13). Every launch shares seed 42, so repeats redraw the same samples: develop at 1+1 and
# add 2+2 later (reusing these launches) only for the final validation of a winner.
#   fullA: GSM8K with 14 prompts per step (8 per rank) and 15 steps: one all-uniform first batch (zero gradient,
#          seen on the 7-prompt workload) gets very unlikely, and the window outlasts a one-step lag.
#   fullB: DAPO-Math, 2,048-token completions: groups stay mixed and longer decodes give the drafter more to win.
_GRAPHS_A = {**GRAPHS, "sizes": (*GRAPHS["sizes"], 576, 640, 704, 768, 832, 896)}  # 56 seqs x (15 + 1) verify tokens
SETTINGS["glimmer_fullA"] = {**_GLMFULL, "entry_config": f"{_CFGS}/glimmer-30b-online-grpo-fullA.yaml", "overhead_s": 240,
                             "arm_specs": {**GLIMMER_FULL_SPECS, "dflash_auto": {**GLIMMER_FULL_SPECS["dflash_auto"],
                                                                               "server_graphs": _GRAPHS_A}},
                             "data": {"per_device_train_batch_size": 8, "per_device_eval_batch_size": 8},
                             "steps": 15, "rounds": 1, "arms": ("plain", "dflash_auto"),
                             "sequence": (("dflash_auto", 1), ("plain", 1)), "step_s": 40.0, "cap_min": 30, "judge_pairs": ()}
# A's base alone (Dec 13): the 1+1 job skipped base by 24 s at the time gate; this reuses its head launch. 25 s/step
# matches the measured ~17 s/step of A's head, so one arm fits a 17-minute cap.
SETTINGS["glimmer_fullA_base"] = {**SETTINGS["glimmer_fullA"], "arms": ("plain",), "sequence": (("plain", 1),),
                                  "step_s": 25.0, "cap_min": 17}
SETTINGS["glimmer_fullB"] = {**_GLMFULL, "entry_config": f"{_CFGS}/glimmer-30b-online-grpo-fullB.yaml", "overhead_s": 240,
                             "data": {**DAPO, "max_completion_length": 2048}, "server_max_len": 3072,
                             "steps": 10, "rounds": 1, "arms": ("plain", "dflash_auto"),
                             "sequence": (("dflash_auto", 1), ("plain", 1)), "step_s": 60.0, "cap_min": 35, "judge_pairs": ()}
# B split across two Modal workspaces (Dec 13): the same setting, one arm per job (base on one, head on the other),
# judged afterwards with judge_split.py --screen. Only the sequence and the cap differ from glimmer_fullB; one arm's
# time gate needs overhead + 10 x 60 s + 120 = 960 s of the 24 min cap after setup and the 200 s reserve.
_SPLIT_DIFF = ("sequence", "cap_min")
SETTINGS["glimmer_fullB_base"] = {**SETTINGS["glimmer_fullB"], "sequence": (("plain", 1),), "cap_min": 24}
SETTINGS["glimmer_fullB_head"] = {**SETTINGS["glimmer_fullB"], "sequence": (("dflash_auto", 1),), "cap_min": 24}
for _n in ("glimmer_fullB_base", "glimmer_fullB_head"):
    assert ({k: v for k, v in SETTINGS[_n].items() if k not in _SPLIT_DIFF}
            == {k: v for k, v in SETTINGS["glimmer_fullB"].items() if k not in _SPLIT_DIFF}), _n
SETTINGS["glimmer_fullheadline"] = {**_GLMFULL, "steps": 10, "rounds": 3, "arms": ("plain", "dflash_async"),
                                    "sequence": tuple((a, r) for r in range(1, 4) for a in ("dflash_async", "plain")),
                                    "cap_min": 60, "judge_pairs": (("plain", "dflash_async"),)}
# opt-gemma (HF Jobs h200x2: GPU 0 the vLLM server, GPU 1 the LoRA trainer; hfjob_run.py). One config for every arm.
GEMMA_CONFIG = f"{_CFGS}/gemma4-26b-a4b-online-grpo-lora12.yaml"
GEMMA_ARM_SPECS = {
    "plain": {"tree": "base", "draft": None, "server": None},
    "async_only": {"tree": "head", "draft": f"{_CFGS}/gemma4-26b-a4b-online-async-only.yaml", "server": None},
    "mtp_async": {"tree": "head", "draft": f"{_CFGS}/gemma4-26b-a4b-online-draft-async.yaml", "server": "assistant"},
    "mtp_sync": {"tree": "head", "draft": f"{_CFGS}/gemma4-26b-a4b-online-draft-sync.yaml", "server": "assistant"},
    # Delta push under audit: each push after the first goes out as a delta, then in full, and the engine must score
    # one row identically after both; the trainer logs both push times (research/push-delta/DESIGN.md).
    "async_delta_audit": {"tree": "head", "draft": f"{_CFGS}/gemma4-26b-a4b-online-async-only.yaml", "server": None,
                          "env": {"HALO_WEIGHT_SYNC_DELTA_PUSH": "audit", "HALO_WEIGHT_SYNC_PARITY_PROBE": "raise"}},
    # vLLM 0.32's adaptive verification: up to 5 drafted tokens, the verified length chosen per request and step from
    # draft confidence and a verify-cost table profiled at server start (at the rollouts' real context length).
    "mtp_adaptive": {"tree": "head", "draft": f"{_CFGS}/gemma4-26b-a4b-online-draft-adaptive.yaml", "server": "assistant",
                     "spec_extra": {"num_speculative_tokens": 5, "enable_adaptive_verification": True},
                     "server_env": {"VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": "1024"}},
}
# step_s / overhead_s are placeholders until the smoke measures them.
_GEM = {**SETTINGS["entry_long"], "entry_config": GEMMA_CONFIG, "arm_specs": GEMMA_ARM_SPECS, "head": "assistant",
        "policy_lr": 1e-5, "server_max_len": 2048, "overhead_s": 330, "step_s": 20.0, "push_every": 1,
        "server_graphs": GRAPHS}
SETTINGS["gemma_smoke"] = {**_GEM, "steps": 4, "rounds": 1, "arms": ("mtp_async", "plain"),
                           "sequence": (("mtp_async", 1), ("plain", 1)), "max_steps_override": True,
                           "cap_min": 30, "judge_pairs": ()}
# Headline pairs (2026-12-08, Ben's "gemma 12"): the config's own max_steps 12, 3 interleaved launches a side, one job per
# pair so each is a self-contained judged pair: plain vs the drafter + async, and plain vs the drafter alone (on-policy).
SETTINGS["gemma_headline"] = {**_GEM, "steps": 12, "rounds": 3, "arms": ("plain", "mtp_async"), "step_s": 12.5,
                              "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "mtp_async")),
                              "cap_min": 55, "judge_pairs": (("plain", "mtp_async"),)}
SETTINGS["gemma_sync"] = {**SETTINGS["gemma_headline"], "arms": ("plain", "mtp_sync"),
                          "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "mtp_sync")),
                          "judge_pairs": (("plain", "mtp_sync"),)}
# Adaptive verification vs today's fixed k=3 (both async, both on the head tree): 3 interleaved launches a side, judged
# with k=3 as base. Kept on a track only if faster with all four checks passing.
SETTINGS["gemma_adaptive"] = {**SETTINGS["gemma_headline"], "arms": ("mtp_async", "mtp_adaptive"),
                              "sequence": tuple((a, r) for r in range(1, 4) for a in ("mtp_async", "mtp_adaptive")),
                              "cap_min": 45, "judge_pairs": (("mtp_async", "mtp_adaptive"),)}
# The delta-push smoke: one head arm on a plain server, 4 steps, hard 14-minute cap ($2.33 at h200x2); 9 min left the
# launch no budget (the run needs overhead + steps + 2 min), so it was skipped.
SETTINGS["gemma_delta"] = {**_GEM, "steps": 4, "rounds": 1, "arms": ("async_delta_audit",),
                           "sequence": (("async_delta_audit", 1),), "max_steps_override": True, "cap_min": 14,
                           "judge_pairs": ()}
# opt-gpt-oss full fine-tune on Modal H200:3 (2026-12-11): Halo's official row gpt-oss-20b-online-grpo-ep2 run unchanged
# (use_peft false, EP2 on 2 trainer ranks, 8 completions a step, 20 steps, lr 1e-6, judged on steps 3-20, rl_metrics
# --gpus 3), GPU 0 the vLLM server, GPUs 1-2 the trainer. Hopper: --attn_implementation=flex_attention on every launch
# (the row's note: the recipe pins FA4 and live sinks need a sink-carrying kernel), base and head alike. The drafting
# keys reach the head tree only through HALO_ROLLOUT_DRAFT. The base tree has the config already (unchanged since the
# base commit). Arms: plain (base tree, no draft); online_async (head tree, the public head trained online at world 2
# and pushed every 2nd policy push, rollout_draft_prefetch); frozen_public_async (head tree, the same head served
# frozen, prefetch on: the fallback FULL_FT_PLAN names if the 2-rank draft path costs debug time). Models and heads
# ride in the setting, so the Modal driver needs no G2_TARGET. step_s / overhead_s are estimates until the smoke
# measures them (LoRA row on H200: server ready 120-170 s, warm step 6.5 s async / 9.5 s plain; full-FT adds the
# 2-rank load and AdamW state, and flex_attention runs uncompiled under EP).
GPTOSS_FULL_CONFIG = "scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml"
GPTOSS_FULL_SPECS = {
    "plain": {"tree": "base", "draft": None, "server": None},
    "online_async": {"tree": "head", "draft": f"{_CFGS}/gptoss-20b-online-draft-async.yaml", "server": "zhuyksir"},
    "frozen_public_async": {"tree": "head", "draft": f"{_CFGS}/gptoss-20b-frozen-draft-async.yaml", "server": "zhuyksir"},
}
_GFULL = {**SETTINGS["entry_long"], "entry_config": GPTOSS_FULL_CONFIG, "arm_specs": GPTOSS_FULL_SPECS,
          "head": "zhuyksir", "model": "unsloth/gpt-oss-20b-BF16", "model_rev": "cc89b3e7fd423253264883a80a4fa5abc619649f",
          "policy_lr": 1e-6, "server_max_len": 2048, "server_graphs": GRAPHS, "push_every": 2,
          "trainer_gpus": 2, "trainer_extra": ("--attn_implementation=flex_attention",),
          "modal_gpu": "H200", "persist_cache": "shared", "persist_cache_key": "gptoss-full-v1",
          "overhead_s": 330, "step_s": 12.0}
# Smoke: the async arm first (it holds the most: behaviour copy + online head + its AdamW), then plain, 5 steps each
# (--max_steps; steps 3-5 warm). Cap 26 min: worst case $7.64 at H200:3 + 24 cores + 192 GiB (g2_poc.py's rate).
SETTINGS["gptoss_fullsmoke"] = {**_GFULL, "steps": 5, "max_steps_override": True, "rounds": 1,
                                "arms": ("online_async", "plain"), "sequence": (("online_async", 1), ("plain", 1)),
                                "cap_min": 26, "judge_pairs": ()}
# The frozen fallback's smoke, same shape and cap.
SETTINGS["gptoss_fullsmoke_frozen"] = {**SETTINGS["gptoss_fullsmoke"], "arms": ("frozen_public_async", "plain"),
                                       "sequence": (("frozen_public_async", 1), ("plain", 1))}
# Headline: the row's 20 steps, 3 launches a side ABAB-interleaved, plain first, judged on steps 3-20 by the base tree's
# rl_metrics + judge. Cap 60 min (fastmodal's ceiling): worst case $17.64, so it needs Ben's OK; the time gate skips
# the last launches if the steps run slower than step_s.
SETTINGS["gptoss_fullheadline"] = {**_GFULL, "steps": 20, "rounds": 3, "arms": ("plain", "online_async"),
                                   "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "online_async")),
                                   "overhead_s": 240, "step_s": 8.0, "cap_min": 60, "judge_pairs": (("plain", "online_async"),)}
SETTINGS["gptoss_fullheadline_frozen"] = {
    **SETTINGS["gptoss_fullheadline"], "arms": ("plain", "frozen_public_async"),
    "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "frozen_public_async")),
    "judge_pairs": (("plain", "frozen_public_async"),)}
# Memory-fix smoke (2026-12-11): the gptoss_fullsmoke async arm spent 19 s on step 3 (no_grad 11.0 s, micro_step 6.2 s,
# plain 0.9 / 1.3) at the first round whose completions reached 1024 tokens; later steps 0.4-0.5 s either way. Suspect:
# allocator pressure (the async arm also holds the behaviour copy, the online head and its AdamW). Three opt-in fixes on
# the head tree, each arm on the official config unchanged, 8 steps (--max_steps), one launch per arm, in the order a
# time-gate skip loses least: async_f12 (expandable segments + worst-shape warm-up), plain (base tree untouched),
# async_f123 (+ behaviour copy in pinned host memory), async_f1 (expandable segments alone). HALO_MEM_LOG on every head
# arm (per-step mem/* peaks and allocator retries). Estimate from that smoke (7.9 min in the container for 2 arms x 5
# steps: async 283 s, plain 175 s, cold start 0.3 min): ~5 min an arm at 8 steps, ~20 min for four, inside the 26-min cap.
_ALLOC = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HALO_MEM_LOG": "1"}
_ASYNC = GPTOSS_FULL_SPECS["online_async"]
GPTOSS_FULL_SPECS2 = {
    "plain": GPTOSS_FULL_SPECS["plain"],
    "async_f12": {**_ASYNC, "env": {**_ALLOC, "HALO_SHAPE_WARMUP": "1"}},
    "async_f123": {**_ASYNC, "draft": f"{_CFGS}/gptoss-20b-online-draft-async-offload.yaml",
                   "env": {**_ALLOC, "HALO_SHAPE_WARMUP": "1"}},
    "async_f1": {**_ASYNC, "env": dict(_ALLOC)},
}
SETTINGS["gptoss_fullsmoke2"] = {**_GFULL, "arm_specs": GPTOSS_FULL_SPECS2, "steps": 8, "max_steps_override": True,
                                 "rounds": 1, "arms": ("async_f12", "plain", "async_f123", "async_f1"),
                                 "sequence": (("async_f12", 1), ("plain", 1), ("async_f123", 1), ("async_f1", 1)),
                                 "overhead_s": 240, "step_s": 8.0, "cold_min": 1, "cap_min": 26, "judge_pairs": ()}
# opt-gemma full fine-tune (2026-12-12; no LoRA main row where a full config exists): the LoRA main's workload with every
# weight trained (use_peft false, lr 1e-6) on 4x H200, GPU 0 the vLLM server, GPUs 1-3 three trainer ranks at EP1 +
# FSDP2 ZeRO-3 with grouped GEMM (code-contests-full-ep1's layout), 24 completions a step. Same server flags and MTP
# drafter as the LoRA settings (served frozen, k=3; no online draft training). Runs on Modal H200:4 (g2_poc.py,
# G2_TARGET=gemma) or HF Jobs h200x4 (hf_jobs.sh FLAVOR=h200x4). Arms: plain (base tree untouched, plain server);
# mtp_async (head tree, the MTP drafter + rollout_draft_prefetch at world 3). step_s / overhead_s are estimates until
# the smoke measures them (LoRA on H200: server ready 95-260 s, launch 182-188 s warm head / 258-268 s plain; full FT
# adds the 3-rank load and AdamW state, and 24 completions instead of 16).
GEMMA_FULL_CONFIG = f"{_CFGS}/gemma4-26b-a4b-online-grpo-full12.yaml"
GEMMA_FULL_SPECS = {
    "plain": {"tree": "base", "draft": None, "server": None},
    "mtp_async": {"tree": "head", "draft": f"{_CFGS}/gemma4-26b-a4b-online-draft-async.yaml", "server": "assistant"},
}
_GMFULL = {**SETTINGS["entry_long"], "entry_config": GEMMA_FULL_CONFIG, "arm_specs": GEMMA_FULL_SPECS,
           "head": "assistant", "target": "gemma", "model": "google/gemma-4-26B-A4B-it",
           "model_rev": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", "policy_lr": 1e-6, "server_max_len": 2048,
           "server_graphs": GRAPHS, "push_every": 1, "trainer_gpus": 3, "modal_gpu": "H200", "modal_gpus": 4,
           "persist_cache": None, "overhead_s": 330, "step_s": 13.0}
# Smoke: the async arm first (it holds the most: the behaviour copy), HALO_MEM_LOG on it for per-step mem/* peaks, then
# plain; 6 steps (--max_steps; steps 3-6 warm). Hard caps keep the worst case under $7: Modal 18 min ($6.79 at H200:4 +
# 24 cores + 192 GiB), HF h200x4 21 min ($7.00, hf_jobs.sh). The time gate may skip plain inside the cap (Modal
# especially); the async arm is the smoke's evidence (memory, no deadlock at world 3, the push accepted).
GEMMA_FULL_SMOKE_SPECS = {**GEMMA_FULL_SPECS,
                          "mtp_async": {**GEMMA_FULL_SPECS["mtp_async"], "env": {"HALO_MEM_LOG": "1"}}}
SETTINGS["gemma_fullsmoke"] = {**_GMFULL, "arm_specs": GEMMA_FULL_SMOKE_SPECS, "steps": 6, "max_steps_override": True,
                               "rounds": 1, "arms": ("mtp_async", "plain"),
                               "sequence": (("mtp_async", 1), ("plain", 1)), "cold_min": 2, "overhead_s": 300,
                               "step_s": 12.0, "cap_min": 18, "hf_cap_min": 21, "judge_pairs": ()}
# Headline: the config's own 12 steps, 3 launches a side ABAB, plain first, judged on steps 3-12 by the base tree's
# rl_metrics (--gpus 4) + judge. Worst case over $10 on either platform: needs Ben's OK.
SETTINGS["gemma_fullheadline"] = {**_GMFULL, "steps": 12, "rounds": 3, "arms": ("plain", "mtp_async"),
                                  "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "mtp_async")),
                                  "overhead_s": 300, "step_s": 12.0, "cap_min": 55, "hf_cap_min": 55,
                                  "judge_pairs": (("plain", "mtp_async"),)}
# opt-gemma draft depth by batch size (2026-12-12): vLLM 0.32's num_speculative_tokens_per_batch_size from the 1x H200
# calibration (g2_poc.py::autotune_gemma -> scripts/benchmarks/rollout_draft/calibrate_draft_depth.py: per-position
# acceptance of the MTP drafter on the full12 rollouts, step cost per batch bucket and depth, k*(B) = argmax tokens/s),
# read from its output file, never written by hand. The head-side server only also gets the H200-tuned fused-MoE tile
# configs (VLLM_TUNED_CONFIG_FOLDER, E=128,N=704; vLLM ships none for this shape) and CUDA graphs for every depth's verify
# shape (the calibration's capture sizes, max_num_seqs 32 >= the 24 completions a full12 step holds, 16 for LoRA).
GEMMA_DEPTH_FILE = "scripts/benchmarks/rollout_draft/draft_depth/gemma4-26b-a4b-h200.json"
GEMMA_MOE_CONFIGS = "scripts/benchmarks/rollout_draft/moe_configs/gemma4-26b-a4b"
GEMMA_AUTO_DRAFT = f"{_CFGS}/gemma4-26b-a4b-online-draft-async-auto.yaml"


def _gemma_depth() -> dict | None:
    here = os.path.dirname(os.path.abspath(__file__))
    for root in (WORKSPACE, os.path.normpath(os.path.join(here, "..", "..", ".."))):
        path = os.path.join(root, GEMMA_DEPTH_FILE)
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)["result"]
    return None


GEMMA_DEPTH = _gemma_depth()
if GEMMA_DEPTH is not None:
    GEMMA_AUTO_ARM = {
        "tree": "head", "draft": GEMMA_AUTO_DRAFT, "server": "assistant",
        "spec_extra": {"num_speculative_tokens": GEMMA_DEPTH["num_speculative_tokens"],
                       "num_speculative_tokens_per_batch_size": GEMMA_DEPTH["num_speculative_tokens_per_batch_size"]},
        "server_env": {"VLLM_TUNED_CONFIG_FOLDER": f"{WORKSPACE}/{GEMMA_MOE_CONFIGS}"},
        "server_graphs": {"max_num_seqs": GEMMA_DEPTH["max_num_seqs"],
                          "sizes": tuple(GEMMA_DEPTH["cudagraph_capture_sizes"])},
    }
    # gemma_fullauto: the base commit (plain) vs the calibrated schedule + tuned MoE + this tree's pipelined weight push,
    # 3 interleaved launches a side, judged with plain as base (a new headline). gemma_auto: fixed k=3 vs the schedule. Full FT (Modal H200:4 or HF h200x4) and the LoRA main (HF h200x2).
    SETTINGS["gemma_fullauto"] = {
        **SETTINGS["gemma_fullheadline"], "arm_specs": {**GEMMA_FULL_SPECS, "mtp_async_auto": GEMMA_AUTO_ARM},
        "arms": ("plain", "mtp_async_auto"),
        "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "mtp_async_auto")),
        "overhead_s": 240, "cap_min": 40, "hf_cap_min": 40, "judge_pairs": (("plain", "mtp_async_auto"),)}
    GEMMA_AUTO_RATIO_ARM = {**GEMMA_AUTO_ARM, "draft": f"{_CFGS}/gemma4-26b-a4b-online-draft-auto-ratio.yaml"}
    # gemma_fullratio: gemma_fullauto with the auto async ratio on the head arm (the reward fix), same judge pair.
    SETTINGS["gemma_fullratio"] = {
        **SETTINGS["gemma_fullauto"], "arm_specs": {**GEMMA_FULL_SPECS, "mtp_auto_ratio": GEMMA_AUTO_RATIO_ARM},
        "arms": ("plain", "mtp_auto_ratio"),
        "sequence": tuple((a, r) for r in range(1, 4) for a in ("plain", "mtp_auto_ratio")),
        "judge_pairs": (("plain", "mtp_auto_ratio"),)}
    SETTINGS["gemma_auto"] = {
        **SETTINGS["gemma_headline"], "arm_specs": {**GEMMA_ARM_SPECS, "mtp_async_auto": GEMMA_AUTO_ARM},
        "arms": ("mtp_async", "mtp_async_auto"),
        "sequence": tuple((a, r) for r in range(1, 4) for a in ("mtp_async", "mtp_async_auto")),
        "cap_min": 45, "judge_pairs": (("mtp_async", "mtp_async_auto"),)}
COLD_MIN = 5  # container start, image from cache, model + head prefetch


def arm_sequence(rounds: int, arms: tuple[str, ...] = ARM_ORDER) -> list[tuple[str, int]]:
    """Each round rotates the arm order by one, so over len(arms) rounds every arm runs first, middle and last once."""
    seq = []
    for r in range(rounds):
        k = r % len(arms)
        seq += [(a, r + 1) for a in arms[k:] + arms[:k]]
    return seq


def setting_sequence(setting: dict) -> list[tuple[str, int]]:
    """The setting's explicit launch order, or its arms rotated over its rounds."""
    if setting.get("sequence"):
        return [tuple(x) for x in setting["sequence"]]
    return arm_sequence(setting["rounds"], tuple(setting["arms"]))


def arm_minutes(setting: dict) -> float:
    """One arm: server ready ~135 s, trainer start ~45 s, the steps, ~20 s of scoring and teardown (2026-12-04)."""
    return (setting.get("overhead_s", 200) + setting["step_s"] * setting["steps"]) / 60


def est_minutes(setting: dict) -> float:
    """A replay-only setting: container start plus its launches in turn. Otherwise: Container start, the arms, and for a replay setting the checkpoint saves (~1 min each) plus the busier GPU's
    replay launches (~2.4 min each: server ready, 2 warm-up + 16 measured rounds)."""
    if setting.get("replay_only"):
        launches = 2 + 2 * len(setting["snapshot_steps"]) + (len(setting["replay_plain_steps"]) - 1)
        return COLD_MIN + launches * setting["launch_min"]
    replay = 0.0
    if setting.get("snapshot_steps"):
        launches = 2 + 2 * len(setting["snapshot_steps"]) + (len(setting.get("replay_plain_steps", ())) - 1)
        replay = len(setting["snapshot_steps"]) + -(-launches // 2) * setting.get("replay_launch_min", 2.4)
    return setting.get("cold_min", COLD_MIN) + len(setting_sequence(setting)) * arm_minutes(setting) + replay


def timeout_s(setting: dict) -> int:
    return int(setting["cap_min"] * 60)


def setting_yaml(base_text: str, policy_lr: float, steps: int, data: dict | None = None) -> str:
    """The base recipe with the setting's policy learning rate, max_steps and data keys (replaced where the base sets
    them, appended otherwise), so rl_metrics reads the same config the trainer ran (it takes max_steps from it)."""
    want = {"learning_rate": f"{policy_lr:g}", "max_steps": str(steps), **{k: str(v) for k, v in (data or {}).items()}}
    out, seen, replacing = [], set(), False
    for line in base_text.splitlines():
        key = line.split(":", 1)[0]
        if replacing and line.startswith((" ", "-")):
            continue  # the replaced key's block list or mapping
        replacing = False
        if ":" in line and not line.startswith((" ", "#", "-")) and key in want:
            line = f"{key}: {want[key]}"
            seen.add(key)
            replacing = True
        out.append(line)
    out += [f"{k}: {v}" for k, v in want.items() if k not in seen]
    return "\n".join(out) + "\n"


def setting_config_text(plan: dict) -> str:
    with open(f"{WORKSPACE}/{plan.get('entry_config', ENTRY_CONFIG)}" if plan.get("entry") else CONFIG) as f:
        return setting_yaml(f.read(), plan["policy_lr"], plan["steps"], plan.get("data"))


# Dockerfile.vllm's server-release patches, installed at /opt/vllm_patches.
PATCHES = ("sitecustomize.py", "vllm_layerwise_reload_patch.py", "vllm_weight_transfer_reinit_patch.py",
           "vllm_reasoning_forced_end_patch.py", "vllm_thinking_budget_completion_patch.py",
           "vllm_image_identity_patch.py", "vllm_topp_split_guard_patch.py")
UV = "env -u UV_SYSTEM_PYTHON -u UV_BREAK_SYSTEM_PACKAGES uv"
# Build steps of the venv, after the files are in place (/opt/halo/*, /opt/vllm_patches/*). The Modal image runs the
# same strings as layers; setup-venv runs them once into a persistent venv.
VENV_STEPS = (
    f"[ -x {VENV}/bin/python ] || {UV} venv {VENV} --python /usr/bin/python3",
    # LD_LIBRARY_PATH emptied so nothing in the build resolves the trainer's libs.
    f"LD_LIBRARY_PATH= {UV} pip install --python {VENV}/bin/python vllm=={VLLM_VERSION}",
    f"{VLLM_ENV} python /opt/halo/patch_vllm_source.py",
    f'NCCL_V=$(python3 /opt/halo/nccl_pin.py /opt/halo/uv.lock) && LD_LIBRARY_PATH= {UV} pip install '
    f'--python {VENV}/bin/python --reinstall --no-deps "nvidia-nccl-cu13==${{NCCL_V}}"',
)
NCCL_COMPAT_STEP = (
    "mkdir -p /opt/nccl_compat/halo/weight_sync/transport"
    " && touch /opt/nccl_compat/halo/__init__.py /opt/nccl_compat/halo/weight_sync/__init__.py"
    " /opt/nccl_compat/halo/weight_sync/transport/__init__.py"
    " && echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *'"
    " > /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py"
)
VENV_DONE = f"{VENV}/.online_e2e_built"


def draft_spec(head: str, extra: dict | None = None) -> dict:
    model, rev = HEADS[head]
    spec = {"method": DRAFT_METHOD, "model": model, "num_speculative_tokens": DRAFT_TOKENS}
    if rev:
        spec["revision"] = rev
    return {**spec, **(extra or {})}


def arm_overrides(arm: str, head: str, draft_lr: float) -> list[str]:
    if arm == "plain":
        return []
    model, rev = HEADS[head]
    keys = [f"--rollout_draft_method={DRAFT_METHOD}", f"--rollout_draft_model={model}", f"--rollout_draft_revision={rev}",
            f"--rollout_draft_tokens={DRAFT_TOKENS}"]
    if arm in ("online", "online_inline"):
        keys += ["--rollout_draft_online=true", f"--rollout_draft_learning_rate={draft_lr:g}"]
    if arm == "online":
        keys += ["--rollout_draft_overlap=true"]
    return keys


def entry_cmd(run_dir: str, config: str = ENTRY_CONFIG, nproc: int = 1, extra: tuple[str, ...] = ()) -> list[str]:
    """run.command's trainer launch, the same on both trees."""
    # --vllm_server_timeout: the trainer starts beside its server and waits for it in the startup preflight (TRL's
    # default 240 s is shorter than a cold start of a large server).
    return ["torchrun", "--standalone", f"--nproc_per_node={nproc}", "scripts/training/grpo/online.py", config,
            f"--output_dir={run_dir}", "--vllm_server_timeout=900", *extra]


def trainer_gpus(plan: dict) -> int:
    """Trainer ranks of a setting: GPU 0 is always the vLLM server, the trainer takes GPUs 1..n."""
    return int(plan.get("trainer_gpus", 1))


def trainer_devices(plan: dict) -> str:
    return ",".join(str(i) for i in range(1, 1 + trainer_gpus(plan)))


def plan_entry_cmd(plan: dict, run_dir: str) -> list[str]:
    """An entry setting's trainer launch: its config, its rank count, its extra flags (both trees), its step override."""
    cmd = entry_cmd(run_dir, plan.get("entry_config", ENTRY_CONFIG), trainer_gpus(plan), tuple(plan.get("trainer_extra", ())))
    return cmd + ([f"--max_steps={plan['steps']}"] if plan.get("max_steps_override") else [])


def entry_tree(arm: str, draft: str = ENTRY_DRAFT, specs: dict | None = None) -> tuple[str, dict]:
    """The tree an entry arm runs and its extra environment."""
    if specs:
        sp = specs[arm]
        env = {"HALO_ROLLOUT_DRAFT": sp["draft"]} if sp["draft"] else {}
        return (BASE if sp["tree"] == "base" else WORKSPACE), {**env, **sp.get("env", {})}
    if arm == "async":
        return WORKSPACE, {"HALO_ROLLOUT_DRAFT": LONG_DRAFT_ASYNC}
    return (WORKSPACE, {"HALO_ROLLOUT_DRAFT": draft}) if arm == "online" else (BASE, {})


def decode_bench(root: str):
    """The branch's own server-flag builder and /metrics reader (stdlib only), so the flags cannot drift from G1/G2."""
    path = f"{root}/scripts/benchmarks/rollout_draft"
    if path not in sys.path:
        sys.path.insert(0, path)
    import decode_bench as module  # noqa: PLC0415

    return module


def graph_args(graphs: dict | None) -> list[str]:
    if not graphs:
        return []
    seqs = [] if graphs.get("max_num_seqs") is None else ["--max-num-seqs", str(graphs["max_num_seqs"])]
    return [*seqs, "--cudagraph-capture-sizes", *map(str, graphs["sizes"])]


def server_cmd(arm: str, head: str, root: str = WORKSPACE, max_len: int = 2048, model: str = MODEL,
               model_rev: str = MODEL_REV, extra: tuple[str, ...] = (), graphs: dict | None = None,
               spec_extra: dict | None = None) -> list[str]:
    db = decode_bench(root)
    args = SERVER_ARGS[:-1] + [str(max_len), *extra, *graph_args(graphs)]  # --max-model-len is SERVER_ARGS' last value
    cfg = {"port": PORT, "server_args": args, "revision": model_rev}
    return [VLLM_ENV, "vllm", "serve", model, *db._process_args(cfg, None if arm == "plain" else draft_spec(head, spec_extra))]


def plan_server(plan: dict, arm_spec: dict | None = None) -> dict:
    """server_cmd's model keywords for a plan (the setting's model, else the target's MODEL); an arm's own
    ``server_graphs`` (a batch-size draft schedule needs graphs for each depth's query length) wins."""
    graphs = (arm_spec or {}).get("server_graphs", plan.get("server_graphs"))
    return {"model": plan.get("model", MODEL), "model_rev": plan.get("model_rev", MODEL_REV),
            "extra": tuple(plan.get("server_extra", ())), "graphs": graphs}


def trainer_cmd(arm: str, head: str, draft_lr: float, run_dir: str, config: str = CONFIG) -> list[str]:
    return ["torchrun", "--standalone", "--nproc_per_node=1", "scripts/training/grpo/online.py", config,
            f"--output_dir={run_dir}", f"--vllm_server_port={PORT}", *arm_overrides(arm, head, draft_lr)]


def sh(cmd: str | list[str], timeout: float = 600, env: dict | None = None, cwd: str | None = None) -> dict:
    shell = isinstance(cmd, str)
    try:
        p = subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
        return {"cmd": cmd if shell else shlex.join(cmd), "rc": p.returncode, "out": (p.stdout + p.stderr)[-60000:]}
    except subprocess.TimeoutExpired as e:
        return {"cmd": str(cmd), "rc": "timeout", "out": str(e)[-2000:]}


def env_with(**extra: str) -> dict:
    env = {**os.environ, **extra}
    env.pop("TENSORBOARD_LOGGING_DIR", None)  # rl_metrics reads the event file only from output_dir
    return env


def probe_report(head: str, draft_lr: float) -> str:
    """Every CPU-side check of both stacks, as one text report. Runs inside the image (Modal or local Docker)."""
    report = []

    def add(title, r):
        report.append(f"\n##### {title}  [rc={r['rc']}]\n$ {r['cmd']}\n{r['out']}")
        print(f"[probe] {title}: rc={r['rc']}", file=sys.stderr, flush=True)

    add("env", sh("command -v python python3; python3 --version; echo PYTHONPATH=$PYTHONPATH; "
                  "echo LD_LIBRARY_PATH=$LD_LIBRARY_PATH; df -h /dev/shm; nproc; free -g", 60))
    add("NCCL pin, trainer (Halo image python)", sh("python3 /opt/halo/nccl_pin.py /opt/halo/uv.lock --verify", 120))
    add("NCCL pin, server (vLLM venv)", sh(f"{VLLM_ENV} python /opt/halo/nccl_pin.py /opt/halo/uv.lock --verify", 180))
    add("Halo verify_image.py release 0.32.0 (vLLM venv)",
        sh(f"cd /opt/halo && {VLLM_ENV} python verify_image.py release {VLLM_VERSION}", 400))
    add("Halo config-schema parity check (vLLM venv)",
        sh(f"cd /opt/halo && {VLLM_ENV} python parity/check.py /opt/halo/parity", 300))
    add("top-p split guard (vLLM venv, Triton interpreter)",
        sh(f"cd /tmp && CUDA_VISIBLE_DEVICES= TRITON_INTERPRET=1 {VLLM_ENV} python /opt/halo/verify_topp_split_guard.py", 300))
    draft_args = server_cmd("online", head)[4:]
    plain_args = server_cmd("plain", head)[4:]
    add("vLLM-side checks (stack, patches, EAGLE-3 taps, drafter loader, draft route, draft server args)",
        sh([VLLM_ENV, "python", f"{KIT}/probe_vllm.py", MODEL, json.dumps(draft_args)], 400))
    add("plain server args", sh([VLLM_ENV, "python", f"{KIT}/probe_vllm.py", MODEL, json.dumps(plain_args), "args-only"], 200))
    arms = {arm: arm_overrides(arm, head, draft_lr) for arm in ARMS}
    head_model, head_rev = HEADS[head]
    add("Halo-side checks (stack, online.py imports, config per arm, EAGLE-3 head)",
        sh(["python3", f"{KIT}/probe_halo.py", CONFIG, json.dumps(arms), head_model, head_rev], 600,
           cwd=WORKSPACE, env=env_with(PYTHONPATH=WORKSPACE, CUDA_VISIBLE_DEVICES="")))
    add("launch commands", {"cmd": "(dry run)", "rc": 0, "out": "\n".join(
        f"[{arm}] server:  {shlex.join(server_cmd(arm, head))}\n[{arm}] trainer: "
        f"{shlex.join(trainer_cmd(arm, head, draft_lr, f'/cache/online_e2e/<stamp>/{arm}/run'))}" for arm in ARMS)})
    add("torchrun present", sh("torchrun --help | head -3", 60))
    # Each setting's config, as the container writes it, through the same parse and a first-row data check.
    for name, st in SETTINGS.items():
        if st.get("replay_only"):
            continue
        path = f"/tmp/g2_poc_{name}.yaml"
        data = dict(st["data"])
        if st.get("longdoc"):  # the probe's small build stands in for the volume's dataset
            add("longdoc: small deterministic build (SQuAD slice, Qwen tokenizer)", sh(
                ["python3", f"{KIT}/longdoc_data.py", "/tmp/longdoc_probe", "--small", "--train-per-bucket", "2",
                 "--replay-per-bucket", "4"], 900, env=env_with(CUDA_VISIBLE_DEVICES="")))
            data["dataset"] = "/tmp/longdoc_probe/train.jsonl"
        with open(path, "w") as f:
            f.write(setting_config_text({"policy_lr": st["policy_lr"], "steps": st["steps"], "data": data}))
        sarms = {arm: arm_overrides(arm, head, draft_lr) for arm in st["arms"]}
        add(f"setting {name}: config per arm + data", sh(["python3", f"{KIT}/probe_halo.py", path, json.dumps(sarms),
                                                          head_model, head_rev, "--no-head"], 600, cwd=WORKSPACE,
                                                         env=env_with(PYTHONPATH=WORKSPACE, CUDA_VISIBLE_DEVICES="")))
    add("replay test: head snapshot, trainer wrapper, snapshot discovery, launches, summary",
        sh(["python3", f"{KIT}/probe_replay.py", head_model, head_rev], 600, cwd=WORKSPACE,
           env=env_with(PYTHONPATH=WORKSPACE, CUDA_VISIBLE_DEVICES="")))
    # The in-container driver side at its container paths: imports, launch commands, the analysis on a saved result.
    add("container.py imports + analysis of a saved result", sh(
        f"cd {KIT} && python3 -c 'import container, analyze, glob, json; "
        f"assert container.WORKSPACE == \"{WORKSPACE}\"; "
        f"[print(r, sorted(analyze.analyze(json.load(open(r)))[\"arms\"])) for r in "
        f"sorted(glob.glob(\"{WORKSPACE}/research/g2-poc/results/*_result_*.json\"))]; "
        f"print(container.server_cmd(\"online\", \"{head}\")[:3])'", 120))
    return "\n".join(report)


def setup_venv() -> int:
    """Build the venv once into VENV (a persistent mount locally); later calls only check the stamp."""
    if subprocess.run(NCCL_COMPAT_STEP, shell=True).returncode:
        return 1
    if os.path.exists(VENV_DONE):
        print(f"[setup] {VENV} already built ({open(VENV_DONE).read().strip()})", flush=True)
        return 0
    for step in VENV_STEPS:
        print(f"[setup] $ {step}", flush=True)
        r = subprocess.run(step, shell=True)
        if r.returncode:
            print(f"[setup] FAILED rc={r.returncode}", flush=True)
            return r.returncode
    with open(VENV_DONE, "w") as f:
        f.write(f"vllm=={VLLM_VERSION}\n")
    print("[setup] done", flush=True)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["probe"]:
        print(probe_report(sys.argv[2], float(sys.argv[3])))
    elif sys.argv[1:2] == ["setup-venv"]:
        sys.exit(setup_venv())
    else:
        sys.exit(__doc__)
