"""G2 PoC: online EAGLE-3 draft during Halo online GRPO, Qwen3-4B-Instruct-2507, 2x H100 in ONE Modal container.

Derived from ~/fast/online_e2e.py (the 2026-12-02 proof, which ran each arm once at the recipe's lr for 10 steps).
GPU 0 runs `vllm serve` (vLLM 0.32.0 venv with Halo's server patches), GPU 1 the trainer
(`torchrun --nproc_per_node=1 scripts/training/grpo/online.py`); policy and draft pushes go over NCCL in the container.

Arms (same config, seeds and data order): plain (no draft), frozen (public EAGLE-3 head, never pushed), online (the
same head trained by the trainer and pushed after every policy push). Settings (kit/e2e_common.py SETTINGS):
  ref    recipe lr 1e-6, 20 steps, 3 rotated rounds -> samples/s base vs draft with a noise band, logprob gap
  drift  lr 1e-5 (x10), 30 steps, 1 round           -> the policy moves; frozen acceptance should fall, online hold

    python g2_poc.py --setting ref                 # FREE: plan, commands, expected and worst-case cost
    python g2_poc.py --probe-local                 # FREE: every CPU check in local Docker
    modal run g2_poc.py::main --setting ref --go         # PAID, 2x H100: needs Ben's OK (see README.md)
    G2_BASE_TREE=<git archive db5cca3f> modal run g2_poc.py::main --setting gptoss_fullsmoke --go   # PAID, 3x H200
    G2_TARGET=gemma modal run g2_poc.py::prefetch_gemma                # CPU only (cents): the weights onto the volume
    G2_TARGET=gemma G2_BASE_TREE=<archive + gemma4 configs> modal run g2_poc.py::main --setting gemma_fullsmoke \
        --head assistant --go                                          # PAID, 4x H200
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time

import modal

sys.path.insert(0, os.path.expanduser("~/fast"))  # fastmodal / fastmodal_multi: the cost meter and the GPU guards
from fastmodal import CPU_CORE_PER_HOUR, MAX_TIMEOUT_S, MEM_GIB_PER_HOUR, SPEND_LOG, h100_function  # noqa: E402
from fastmodal_multi import cost_meter_gpus, cpu_function, h100x2_function, hourly_rate  # noqa: E402

# A replay-only setting runs on one H100 (fastmodal's guards): its container sizing.
ONE_CPU, ONE_MEM_GIB = 8, 64

# ---------------------------------------------------------------------------------------------------------------
# What runs
# ---------------------------------------------------------------------------------------------------------------
HERE = pathlib.Path(__file__).resolve().parent
CORE = str(HERE.parents[1]) if len(HERE.parents) > 1 and (HERE.parents[1] / "halo").is_dir() else "/workspace"  # this checkout (branch g2-poc); in the container the file is /root/g2_poc.py
LOCAL_KIT = HERE / "kit"
BASE_TREE = os.environ.get("G2_BASE_TREE", "")
# The shared definitions live beside the driver: ./kit locally, /opt/online_e2e in the container.
for _kit in (str(LOCAL_KIT), "/opt/online_e2e"):
    if os.path.isdir(_kit) and _kit not in sys.path:
        sys.path.insert(0, _kit)
from e2e_common import (  # noqa: E402
    BASE, ENTRY_CONFIG, ENTRY_DRAFT, HALO_IMAGE, HEADS, KIT, MODEL, MODEL_REV, NCCL_COMPAT_STEP, PATCHES, SETTINGS, VENV_STEPS, VLLM_ENV, WORKSPACE,
    draft_spec, entry_cmd, entry_tree, est_minutes, plan_entry_cmd, plan_server, probe_report, server_cmd, timeout_s,
    trainer_cmd, trainer_devices,
)
from e2e_common import setting_sequence  # noqa: E402
import container  # noqa: E402  (the in-container side: kit/container.py, /opt/online_e2e/container.py in Modal)

# Container sizing (cost meter and the function spec agree).
CPU, MEM_GIB = 12, 96
# The gptoss_full* settings (setting["modal_gpu"] == "H200"): 3x H200 in one container, GPU 0 the vLLM server, GPUs 1-2
# the EP2 trainer. Requested as H200 explicitly (an "H100" request may land on H200 anyway). Modal list price
# $0.001386/s per H200 (FULL_FT_PLAN.md section 3), plus fastmodal's CPU and memory rates.
H200_PER_HOUR = 4.99
H200_GPUS, H200_CPU, H200_MEM_GIB = 3, 24, 192


def h200_rate(gpus: int = H200_GPUS) -> float:
    return gpus * H200_PER_HOUR + H200_CPU * CPU_CORE_PER_HOUR + H200_MEM_GIB * MEM_GIB_PER_HOUR


def h200x3_function(app, *, timeout: int, **kwargs):
    """app.function(...) locked to exactly 3x H200 in one container, one container, timeout under fastmodal's ceiling."""
    if "gpu" in kwargs or "max_containers" in kwargs or not 0 < timeout <= MAX_TIMEOUT_S:
        raise ValueError(f"h200x3_function sets gpu/max_containers itself and takes a timeout of 1..{MAX_TIMEOUT_S}s")
    return app.function(gpu=f"H200:{H200_GPUS}", max_containers=1, timeout=timeout, **kwargs)


def h200x4_function(app, *, timeout: int, **kwargs):
    """The 4x H200 sibling (opt-gemma full: GPU 0 the vLLM server, GPUs 1-3 the trainer), the same guards."""
    if "gpu" in kwargs or "max_containers" in kwargs or not 0 < timeout <= MAX_TIMEOUT_S:
        raise ValueError(f"h200x4_function sets gpu/max_containers itself and takes a timeout of 1..{MAX_TIMEOUT_S}s")
    return app.function(gpu="H200:4", max_containers=1, timeout=timeout, **kwargs)


@contextlib.contextmanager
def cost_meter_h200(label: str, gpus: int = H200_GPUS):
    """fastmodal_multi.cost_meter_gpus at the H200:<gpus> rate, appending to the same spend.log."""
    start, status = time.monotonic(), "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        secs = time.monotonic() - start
        cost = secs / 3600 * h200_rate(gpus)
        print(f"[cost] {label}: {secs / 60:.1f} min on {gpus}xH200, about ${cost:.2f} (upper bound, {status})")
        with SPEND_LOG.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},{label},{status},{secs:.0f}s,${cost:.3f}\n")
# ---------------------------------------------------------------------------------------------------------------
# Image: Halo's trainer image + vLLM 0.32.0 in a venv, patched as Dockerfile.vllm's server-release stage
# ---------------------------------------------------------------------------------------------------------------
def build_image() -> modal.Image:
    """The same steps local_probe.sh runs into a persistent venv, here as image layers."""
    image = (
        modal.Image.from_registry(HALO_IMAGE)
        .entrypoint([])
        .run_commands('command -v python >/dev/null || ln -sf "$(command -v python3)" /usr/local/bin/python')
        .add_local_file(LOCAL_KIT / "vllm_env.sh", VLLM_ENV, copy=True)
        .run_commands(f"chmod +x {VLLM_ENV}", *VENV_STEPS[:2])
    )
    for name in ("engine_source_patch.py", "nccl_pin.py"):
        image = image.add_local_file(f"{CORE}/docker/{name}", f"/opt/halo/{name}", copy=True)
    image = (
        image.add_local_file(f"{CORE}/uv.lock", "/opt/halo/uv.lock", copy=True)
        .add_local_file(f"{CORE}/docker/vllm/patches/patch_vllm_source.py", "/opt/halo/patch_vllm_source.py", copy=True)
        .add_local_file(f"{CORE}/docker/vllm/verify_image.py", "/opt/halo/verify_image.py", copy=True)
        .add_local_file(f"{CORE}/docker/vllm/patches/verify_topp_split_guard.py", "/opt/halo/verify_topp_split_guard.py",
                        copy=True)
        .add_local_dir(f"{CORE}/docker/vllm/parity", "/opt/halo/parity", copy=True)
    )
    for name in PATCHES:
        image = image.add_local_file(f"{CORE}/docker/vllm/patches/{name}", f"/opt/vllm_patches/{name}", copy=True)
    image = (
        image.run_commands(*VENV_STEPS[2:], NCCL_COMPAT_STEP)
        .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false",
              # The kit's model-level defaults (server flags, draft method, heads) follow G2_TARGET in the container
              # as on this host; unset keeps the qwen default (no change for the other settings).
              **({"G2_TARGET": os.environ["G2_TARGET"]} if os.environ.get("G2_TARGET") else {})})
        # Mounted at start (no rebuild on edit): the spec-core checkout as the trainer's /workspace, this kit.
        .add_local_dir(CORE, WORKSPACE, ignore=[".git", ".ruff_cache", "**/__pycache__", ".venv"])
        .add_local_dir(LOCAL_KIT, KIT)
        .add_local_python_source("fastmodal", "fastmodal_multi")
    )
    # The entry setting's base tree: `git archive <base_commit>` unpacked at G2_BASE_TREE, mounted at /base.
    return image.add_local_dir(BASE_TREE, BASE, ignore=["**/__pycache__"]) if BASE_TREE else image


app = modal.App("online-e2e")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
image = build_image()


# One Modal function per setting, since the hard timeout is fixed at decoration. The inner budget kills every child
# 150 s before Modal's timeout.
_T = {name: timeout_s(st) for name, st in SETTINGS.items()}
_SPEC = dict(image=image, volumes={"/cache": hf_cache}, cpu=CPU, memory=MEM_GIB * 1024)


@h100x2_function(app, timeout=_T["ref"], **_SPEC)
def e2e_ref(plan: dict) -> dict:
    return container.run_setting(plan, _T["ref"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["drift"], **_SPEC)
def e2e_drift(plan: dict) -> dict:
    return container.run_setting(plan, _T["drift"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["combo"], **_SPEC)
def e2e_combo(plan: dict) -> dict:
    return container.run_setting(plan, _T["combo"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["gsm_combo"], **_SPEC)
def e2e_gsm_combo(plan: dict) -> dict:
    return container.run_setting(plan, _T["gsm_combo"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["gsm_stable"], **_SPEC)
def e2e_gsm_stable(plan: dict) -> dict:
    return container.run_setting(plan, _T["gsm_stable"] - 150, hf_cache.commit)


@h100_function(app, timeout=_T["clean_speed"], image=image, volumes={"/cache": hf_cache}, cpu=ONE_CPU,
               memory=ONE_MEM_GIB * 1024)
def e2e_clean_speed(plan: dict) -> dict:
    return container.run_clean_replay(plan, _T["clean_speed"] - 120, hf_cache.commit)


@h100x2_function(app, timeout=_T["longdoc"], **_SPEC)
def e2e_longdoc(plan: dict) -> dict:
    return container.run_setting(plan, _T["longdoc"] - 120, hf_cache.commit)


@h100x2_function(app, timeout=_T["drift_clean"], **_SPEC)
def e2e_drift_clean(plan: dict) -> dict:
    return container.run_setting(plan, _T["drift_clean"] - 120, hf_cache.commit)


@h100x2_function(app, timeout=_T["drift_proof"], **_SPEC)
def e2e_drift_proof(plan: dict) -> dict:
    return container.run_setting(plan, _T["drift_proof"] - 120, hf_cache.commit)


@h100x2_function(app, timeout=_T["replay"], **_SPEC)
def e2e_replay(plan: dict) -> dict:
    return container.run_setting(plan, _T["replay"] - 120, hf_cache.commit)


@h100x2_function(app, timeout=_T["entry"], **_SPEC)
def e2e_entry(plan: dict) -> dict:
    return container.run_setting(plan, _T["entry"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["entry_fix"], **_SPEC)
def e2e_entry_fix(plan: dict) -> dict:
    return container.run_setting(plan, _T["entry_fix"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["entry_full"], **_SPEC)
def e2e_entry_full(plan: dict) -> dict:
    return container.run_setting(plan, _T["entry_full"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["entry_long"], **_SPEC)
def e2e_entry_long(plan: dict) -> dict:
    return container.run_setting(plan, _T["entry_long"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["entry_long_plain"], **_SPEC)
def e2e_entry_long_plain(plan: dict) -> dict:
    return container.run_setting(plan, _T["entry_long_plain"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["entry_long_async"], **_SPEC)
def e2e_entry_long_async(plan: dict) -> dict:
    return container.run_setting(plan, _T["entry_long_async"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["headline"], **_SPEC)
def e2e_headline(plan: dict) -> dict:
    return container.run_setting(plan, _T["headline"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["ablation"], **_SPEC)
def e2e_ablation(plan: dict) -> dict:
    return container.run_setting(plan, _T["ablation"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["startup_check"], **_SPEC)
def e2e_startup_check(plan: dict) -> dict:
    return container.run_setting(plan, _T["startup_check"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["adaptive"], **_SPEC)
def e2e_adaptive(plan: dict) -> dict:
    return container.run_setting(plan, _T["adaptive"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["k4"], **_SPEC)
def e2e_k4(plan: dict) -> dict:
    return container.run_setting(plan, _T["k4"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["ministral_smoke"], **_SPEC)
def e2e_ministral_smoke(plan: dict) -> dict:
    return container.run_setting(plan, _T["ministral_smoke"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["ministral_headline"], **_SPEC)
def e2e_ministral_headline(plan: dict) -> dict:
    return container.run_setting(plan, _T["ministral_headline"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["ministral_ablation"], **_SPEC)
def e2e_ministral_ablation(plan: dict) -> dict:
    return container.run_setting(plan, _T["ministral_ablation"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["entry_long_smoke"], **_SPEC)
def e2e_entry_long_smoke(plan: dict) -> dict:
    return container.run_setting(plan, _T["entry_long_smoke"] - 150, hf_cache.commit)


@h100x2_function(app, timeout=_T["combo_fill"], **_SPEC)
def e2e_combo_fill(plan: dict) -> dict:
    return container.run_setting(plan, _T["combo_fill"] - 150, hf_cache.commit)


# gpt-oss-20b full fine-tune (the official ep2 row) on 3x H200.
_SPEC_H200 = dict(image=image, volumes={"/cache": hf_cache}, cpu=H200_CPU, memory=H200_MEM_GIB * 1024)


@h200x3_function(app, timeout=_T["gptoss_fullsmoke"], **_SPEC_H200)
def e2e_gptoss_fullsmoke(plan: dict) -> dict:
    return container.run_setting(plan, _T["gptoss_fullsmoke"] - 150, hf_cache.commit)


@h200x3_function(app, timeout=_T["gptoss_fullsmoke_frozen"], **_SPEC_H200)
def e2e_gptoss_fullsmoke_frozen(plan: dict) -> dict:
    return container.run_setting(plan, _T["gptoss_fullsmoke_frozen"] - 150, hf_cache.commit)


@h200x3_function(app, timeout=_T["gptoss_fullheadline"], **_SPEC_H200)
def e2e_gptoss_fullheadline(plan: dict) -> dict:
    return container.run_setting(plan, _T["gptoss_fullheadline"] - 150, hf_cache.commit)


@h200x3_function(app, timeout=_T["gptoss_fullheadline_frozen"], **_SPEC_H200)
def e2e_gptoss_fullheadline_frozen(plan: dict) -> dict:
    return container.run_setting(plan, _T["gptoss_fullheadline_frozen"] - 150, hf_cache.commit)


@h200x3_function(app, timeout=_T["gptoss_fullsmoke2"], **_SPEC_H200)
def e2e_gptoss_fullsmoke2(plan: dict) -> dict:
    return container.run_setting(plan, _T["gptoss_fullsmoke2"] - 150, hf_cache.commit)


# opt-gemma full fine-tune on 4x H200 (G2_TARGET=gemma: the kit's gemma server flags, MTP drafter and heads).
@h200x4_function(app, timeout=_T["gemma_fullsmoke"], **_SPEC_H200)
def e2e_gemma_fullsmoke(plan: dict) -> dict:
    return container.run_setting(plan, _T["gemma_fullsmoke"] - 150, hf_cache.commit)


@h200x4_function(app, timeout=_T["gemma_fullheadline"], **_SPEC_H200)
def e2e_gemma_fullheadline(plan: dict) -> dict:
    return container.run_setting(plan, _T["gemma_fullheadline"] - 150, hf_cache.commit)


# The release and its drafter onto the volume on a CPU container (cents), so the 4x H200 job's own prefetch is a cache
# hit and its time gate spends the cap on the arms.
@cpu_function(app, timeout=900, image=image, volumes={"/cache": hf_cache}, cpu=4, memory=16 * 1024)
def prefetch_weights(repos: list) -> str:
    from huggingface_hub import snapshot_download

    paths = [snapshot_download(r, revision=v, ignore_patterns=["consolidated*"]) for r, v in repos]
    hf_cache.commit()
    return "\n".join(paths)


H200_FNS = {"gemma_fullsmoke": e2e_gemma_fullsmoke, "gemma_fullheadline": e2e_gemma_fullheadline,
            "gptoss_fullsmoke": e2e_gptoss_fullsmoke, "gptoss_fullsmoke2": e2e_gptoss_fullsmoke2, "gptoss_fullsmoke_frozen": e2e_gptoss_fullsmoke_frozen,
            "gptoss_fullheadline": e2e_gptoss_fullheadline,
            "gptoss_fullheadline_frozen": e2e_gptoss_fullheadline_frozen}


# ---------------------------------------------------------------------------------------------------------------
# CPU-only probe: the image builds, both stacks import, NCCL pins agree, configs parse, commands parse
# ---------------------------------------------------------------------------------------------------------------
@cpu_function(app, timeout=900, image=image, volumes={"/cache": hf_cache}, cpu=4, memory=16 * 1024)
def probe_remote(head: str, draft_lr: float) -> str:
    text = probe_report(head, draft_lr)
    hf_cache.commit()
    return text


# ---------------------------------------------------------------------------------------------------------------
# Entrypoints
# ---------------------------------------------------------------------------------------------------------------
def _plan(setting: str, head: str, draft_lr: float) -> dict:
    st = SETTINGS.get(setting, {})
    if st.get("target", "qwen") != os.environ.get("G2_TARGET", "qwen"):
        raise SystemExit(f"{setting} needs G2_TARGET={st['target']} (the kit's server flags and heads follow it)")
    head = st.get("head", head)  # a setting's own head wins (gemma: "assistant")
    if setting not in SETTINGS or head not in HEADS:
        raise SystemExit(f"setting from {sorted(SETTINGS)}, head from {sorted(HEADS)}")
    if st.get("replay_only"):
        return {"setting": setting, **st}
    return {"setting": setting, **st, "sequence": setting_sequence(st), "head": head,
            "draft_lr": draft_lr,
            "model": st.get("model", MODEL), "model_rev": st.get("model_rev", MODEL_REV), "draft": draft_spec(head)}


def print_plan(setting: str, head: str, draft_lr: float) -> dict:
    plan = _plan(setting, head, draft_lr)
    if plan.get("replay_only"):
        rate = hourly_rate(1, ONE_CPU, ONE_MEM_GIB)
        est, cap = est_minutes(plan), timeout_s(plan) / 60
        print(json.dumps(plan, indent=1, default=str))
        print(f"expected: ~{est:.0f} min -> ~${est / 60 * rate:.2f}; worst case (hard timeout) {cap:.0f} min -> "
              f"${cap / 60 * rate:.2f}  (1x H100 + {ONE_CPU} cores + {ONE_MEM_GIB} GiB at ${rate:.2f}/h)")
        return plan
    h200 = plan.get("modal_gpu") == "H200"
    gpus = plan.get("modal_gpus", H200_GPUS)
    rate = h200_rate(gpus) if h200 else hourly_rate(2, CPU, MEM_GIB)
    est, cap = est_minutes(plan), timeout_s(plan) / 60
    print(json.dumps({k: v for k, v in plan.items() if k != "sequence"}, indent=1))
    print("sequence:", " ".join(f"{a}-r{r}" for a, r in plan["sequence"]))
    for arm in plan["arms"]:
        sp = (plan.get("arm_specs") or {}).get(arm)
        srv_arm, srv_head = ("plain", head) if sp and not sp["server"] else (arm, sp["server"] if sp else head)
        print(f"[{arm}] server:  {shlex.join(server_cmd(srv_arm, srv_head, CORE, plan.get('server_max_len', 2048), **plan_server(plan)))}")
        run_dir = f"/cache/g2_poc/<stamp>/{arm}/run"
        if plan.get("entry"):
            tree, env = entry_tree(arm, plan.get("entry_draft", ENTRY_DRAFT), plan.get("arm_specs"))
            print(f"[{arm}] trainer: (cd {tree}) CUDA_VISIBLE_DEVICES={trainer_devices(plan)} "
                  f"{' '.join(f'{k}={v}' for k, v in env.items())} {shlex.join(plan_entry_cmd(plan, run_dir))}")
        else:
            print(f"[{arm}] trainer: {shlex.join(trainer_cmd(arm, head, draft_lr, run_dir, '<dir>/config.yaml'))}")
    box = (f"{gpus}x H200 + {H200_CPU} cores + {H200_MEM_GIB} GiB" if h200 else f"2x H100 + {CPU} cores + {MEM_GIB} GiB")
    print(f"expected: ~{est:.0f} min -> ~${est / 60 * rate:.2f}; worst case (hard timeout) {cap:.0f} min -> "
          f"${cap / 60 * rate:.2f}  ({box} at ${rate:.2f}/h)")
    return plan


@app.local_entrypoint()
def main(go: bool = False, setting: str = "ref", head: str = "taobao", draft_lr: float = 1e-5):
    plan = print_plan(setting, head, draft_lr)
    if not go:
        print("dry run only: add --go to launch (paid; needs Ben's OK)")
        return
    if setting in H200_FNS:
        if not BASE_TREE:
            raise SystemExit("the plain arm runs the base tree: set G2_BASE_TREE to `git archive <base_commit>`")
        with cost_meter_h200(f"g2-poc {setting} head={plan['head']}", plan.get("modal_gpus", H200_GPUS)):
            res = H200_FNS[setting].remote(plan)
        path = HERE / f"g2_poc_{setting}_result_{time.strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(res, indent=1, default=str))
        print(container.render(res.get("summary") or {"arms": {}}))
        print(json.dumps({"verdict": res.get("verdict"), "kit_verdicts": res.get("kit_verdicts")}, indent=1, default=str))
        print("saved", path, "| volume dir", res.get("dir"))
        return
    if plan.get("replay_only"):
        with cost_meter_gpus(f"g2-poc {setting} (replay-only)", gpus=1, cpu=ONE_CPU, mem_gib=ONE_MEM_GIB):
            res = e2e_clean_speed.remote(plan)
        path = HERE / f"g2_poc_{setting}_result_{time.strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(res, indent=1, default=str))
        print("saved", path, "| volume dir", res.get("dir"))
        return
    fn = {"ref": e2e_ref, "drift": e2e_drift, "combo": e2e_combo, "combo_fill": e2e_combo_fill,
          "gsm_combo": e2e_gsm_combo, "gsm_stable": e2e_gsm_stable,
          "replay": e2e_replay, "drift_proof": e2e_drift_proof, "drift_clean": e2e_drift_clean, "longdoc": e2e_longdoc, "entry": e2e_entry, "entry_fix": e2e_entry_fix, "entry_full": e2e_entry_full,
          "entry_long": e2e_entry_long, "entry_long_plain": e2e_entry_long_plain,
          "entry_long_smoke": e2e_entry_long_smoke, "entry_long_async": e2e_entry_long_async,
          "headline": e2e_headline, "ablation": e2e_ablation, "startup_check": e2e_startup_check, "adaptive": e2e_adaptive, "k4": e2e_k4,
          "ministral_smoke": e2e_ministral_smoke, "ministral_headline": e2e_ministral_headline,
          "ministral_ablation": e2e_ministral_ablation}[setting]
    if (setting.startswith("entry") or plan.get("entry")) and not BASE_TREE:
        raise SystemExit("the entry setting runs the base tree too: set G2_BASE_TREE to `git archive <base_commit>`")
    with cost_meter_gpus(f"g2-poc {setting} head={head} lr={draft_lr:g}", gpus=2, cpu=CPU, mem_gib=MEM_GIB):
        res = fn.remote(plan)
    path = HERE / f"g2_poc_{setting}_result_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=1, default=str))
    print(container.render(res.get("summary") or {"arms": {}}))
    print(json.dumps({"verdict": res.get("verdict")}, indent=1, default=str))
    for pair, v in (res.get("kit_verdicts") or {}).items():  # the kit's own judge of each entry pair
        if isinstance(v, dict) and "speedup" in v:
            print(f"KIT {pair}: base {v['base_rate']:.4f} head {v['head_rate']:.4f} speedup {v['speedup']:.3f} "
                  f"margin {v['noise_margin']:.3f} checks {json.dumps({c: x['pass'] for c, x in v['checks'].items()})}")
    print("saved", path, "| volume dir", res.get("dir"))


@app.local_entrypoint()
def prefetch_gemma():
    """CPU only: Gemma 4 26B-A4B-it and its MTP drafter (the pinned revisions) onto the hf-cache volume."""
    st = SETTINGS["gemma_fullsmoke"]
    repos = [(st["model"], st["model_rev"]), HEADS[st["head"]]]
    with cost_meter_gpus("g2-poc gemma weight prefetch (CPU)", gpus=0, cpu=4, mem_gib=16):
        print(prefetch_weights.remote(repos))


@app.local_entrypoint()
def probe(head: str = "taobao", draft_lr: float = 1e-5):
    with cost_meter_gpus("g2-poc CPU probe", gpus=0, cpu=4, mem_gib=16):
        text = probe_remote.remote(head, draft_lr)
    path = HERE / "g2_poc_probe.log"
    path.write_text(text)
    print(text)
    print("saved", path)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description="Plan (default) or run the free local CPU probe; Modal runs use `modal run`.")
    cli.add_argument("--probe-local", action="store_true", help="run every CPU check in Docker on this host (free)")
    cli.add_argument("--setting", default="ref", choices=sorted(SETTINGS))
    cli.add_argument("--head", default="taobao", choices=sorted(HEADS))
    cli.add_argument("--draft-lr", type=float, default=1e-5)
    opts = cli.parse_args()
    if opts.probe_local:
        sys.exit(subprocess.run(["bash", str(LOCAL_KIT / "local_probe.sh"), opts.head, f"{opts.draft_lr:g}"]).returncode)
    print_plan(opts.setting, opts.head, opts.draft_lr)
    print("dry run only: `modal run g2_poc.py::main --setting <s> --go` launches (paid; needs Ben's OK)")
