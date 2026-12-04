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
KIT = "/opt/online_e2e"
WORKSPACE = "/workspace"
CONFIG = f"{KIT}/qwen3-4b-online-grpo-1gpu.yaml"

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"  # the revision the kit's qwen3-4b rows pin
HEADS = {
    # Trained on Qwen3-4B-Instruct-2507 itself: the realistic case (a usable public head for the served policy).
    "taobao": ("taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3", "75313dfbc1b77b356c9315e6533d5b05a523dc34"),
    # Trained on the original (hybrid-thinking) Qwen3-4B: a mismatched start, so online training has more to fix.
    "angelslim": ("AngelSlim/Qwen3-4B_eagle3", "fd331e59626c8e95c392381a16ee59d518727fbb"),
}
DRAFT_TOKENS = 3
PORT = 8000
SERVER_ARGS = ["--gpu-memory-utilization", "0.85", "--max-model-len", "2048"]
ARM_ORDER = ("plain", "frozen", "online")
STEPS = 10  # the base yaml's max_steps; a setting overrides it (setting_yaml)

# Settings of the G2 PoC. "ref": the recipe's own policy lr, 20 steps (the reference rl row's length), every arm three
# times in rotated order, for samples/s with a noise band. "drift": the policy lr x10 and 30 steps, one round, so the
# policy moves enough within the run that a frozen head's acceptance falls and an online head's should not.
SETTINGS = {
    "ref": {"policy_lr": 1e-6, "steps": 20, "rounds": 3},
    "drift": {"policy_lr": 1e-5, "steps": 30, "rounds": 1},
}


def arm_sequence(rounds: int, arms: tuple[str, ...] = ARM_ORDER) -> list[tuple[str, int]]:
    """Each round rotates the arm order by one, so over len(arms) rounds every arm runs first, middle and last once."""
    seq = []
    for r in range(rounds):
        k = r % len(arms)
        seq += [(a, r + 1) for a in arms[k:] + arms[:k]]
    return seq


def setting_yaml(base_text: str, policy_lr: float, steps: int) -> str:
    """The base recipe with the setting's policy learning rate and max_steps, so rl_metrics reads the same config the
    trainer ran (it takes max_steps from the config file)."""
    out = []
    for line in base_text.splitlines():
        if line.startswith("learning_rate:"):
            line = f"learning_rate: {policy_lr:g}"
        elif line.startswith("max_steps:"):
            line = f"max_steps: {steps}"
        out.append(line)
    text = "\n".join(out) + "\n"
    assert f"learning_rate: {policy_lr:g}" in text and f"max_steps: {steps}" in text, "base yaml lacks a key"
    return text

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


def draft_spec(head: str) -> dict:
    model, rev = HEADS[head]
    return {"method": "eagle3", "model": model, "revision": rev, "num_speculative_tokens": DRAFT_TOKENS}


def arm_overrides(arm: str, head: str, draft_lr: float) -> list[str]:
    if arm == "plain":
        return []
    model, rev = HEADS[head]
    keys = ["--rollout_draft_method=eagle3", f"--rollout_draft_model={model}", f"--rollout_draft_revision={rev}",
            f"--rollout_draft_tokens={DRAFT_TOKENS}"]
    if arm == "online":
        keys += ["--rollout_draft_online=true", f"--rollout_draft_learning_rate={draft_lr:g}"]
    return keys


def decode_bench(root: str):
    """The branch's own server-flag builder and /metrics reader (stdlib only), so the flags cannot drift from G1/G2."""
    path = f"{root}/scripts/benchmarks/rollout_draft"
    if path not in sys.path:
        sys.path.insert(0, path)
    import decode_bench as module  # noqa: PLC0415

    return module


def server_cmd(arm: str, head: str, root: str = WORKSPACE) -> list[str]:
    db = decode_bench(root)
    cfg = {"port": PORT, "server_args": SERVER_ARGS, "revision": MODEL_REV}
    return [VLLM_ENV, "vllm", "serve", MODEL, *db._process_args(cfg, None if arm == "plain" else draft_spec(head))]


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
    arms = {arm: arm_overrides(arm, head, draft_lr) for arm in ARM_ORDER}
    head_model, head_rev = HEADS[head]
    add("Halo-side checks (stack, online.py imports, config per arm, EAGLE-3 head)",
        sh(["python3", f"{KIT}/probe_halo.py", CONFIG, json.dumps(arms), head_model, head_rev], 600,
           cwd=WORKSPACE, env=env_with(PYTHONPATH=WORKSPACE, CUDA_VISIBLE_DEVICES="")))
    add("launch commands", {"cmd": "(dry run)", "rc": 0, "out": "\n".join(
        f"[{arm}] server:  {shlex.join(server_cmd(arm, head))}\n[{arm}] trainer: "
        f"{shlex.join(trainer_cmd(arm, head, draft_lr, f'/cache/online_e2e/<stamp>/{arm}/run'))}" for arm in ARM_ORDER)})
    add("torchrun present", sh("torchrun --help | head -3", 60))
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
