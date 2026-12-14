"""HF Jobs driver of the G2 PoC kit for the HF Jobs targets (gptoss, glimmer, gemma, ministral; the target is the
setting's prefix):
the container-side half of what g2_poc.py does on Modal, for one h200x2 job (GPU 0 the vLLM server, GPU 1 the LoRA
trainer; the gemma_full settings: h200x4, GPUs 1-3 the trainer). The launcher (hf_jobs.sh) stages this checkout at /repo/head and the base commit's tree at /repo/base
(read-only), then runs

    python3 /repo/head/research/g2-poc/hfjob_run.py <setting> [budget_min]

It copies both trees to writable /work, builds the vLLM 0.32.0 venv exactly as the Modal image does (kit/e2e_common.py
VENV_STEPS), runs container.run_setting, prints one compact ROW line per finished arm and, at the end, the result as a
gzip+base64 BLOB between markers, so the numbers survive log truncation.
"""

from __future__ import annotations

import base64
import glob
import gzip
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

T0 = time.monotonic()
TARGET = sys.argv[1].split("_")[0]  # gptoss_*, glimmer_*, gemma_* or ministral_* settings
# Per target: the prefix of its config files (the base tree gets them copied in). A verbose target (gemma, as its runs
# did) puts every logged series in a ROW and greps each arm's logs into the job log; the others keep the
# phase/prefetch/draft/sampling/completion/reward series only.
CONFIG_PREFIX = {"gptoss": "gptoss-", "glimmer": "glimmer-", "gemma": "gemma4-", "ministral": "ministral3-"}
VERBOSE = {"gemma", "ministral"}
os.environ.update({"G2_TARGET": TARGET, "G2_WORKSPACE": "/work/head", "G2_BASE": "/work/base",
                   "G2_KIT": "/work/head/research/g2-poc/kit", "HF_HOME": os.environ.get("G2_HF_HOME", "/tmp/hf"), "HF_HUB_ENABLE_HF_TRANSFER": "0",
                   "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
OUT_ROOT = "/tmp/g2out"


def sh(cmd: str, timeout: int = 1800) -> int:
    print(f"[hfjob] $ {cmd[:200]}", flush=True)
    t = time.monotonic()
    rc = subprocess.run(cmd, shell=True, timeout=timeout).returncode
    print(f"[hfjob]   rc={rc} in {time.monotonic() - t:.0f}s", flush=True)
    return rc


def stage() -> None:
    # /repo is a bucket mount: one tarball per tree (thousands of small reads from it are slow), extracted to /work.
    os.makedirs("/work", exist_ok=True)
    os.makedirs("/work/base", exist_ok=True)
    if sh("tar -xzf /repo/base.tgz -C /work/base"):
        raise RuntimeError("base extraction failed")
    h = "/work/head"
    os.makedirs("/work/base/scripts/benchmarks/rollout_draft/configs", exist_ok=True)
    for cfg in glob.glob(f"{h}/scripts/benchmarks/rollout_draft/configs/{CONFIG_PREFIX[TARGET]}*.yaml"):  # the base tree runs the same file
        shutil.copy(cfg, f"/work/base/scripts/benchmarks/rollout_draft/configs/")
    os.makedirs("/opt/halo", exist_ok=True)
    os.makedirs("/opt/vllm_patches", exist_ok=True)
    for src, dst in [(f"{h}/research/g2-poc/kit/vllm_env.sh", "/opt/halo/vllm_env.sh"),
                     (f"{h}/docker/engine_source_patch.py", "/opt/halo/engine_source_patch.py"),
                     (f"{h}/docker/nccl_pin.py", "/opt/halo/nccl_pin.py"), (f"{h}/uv.lock", "/opt/halo/uv.lock"),
                     (f"{h}/docker/vllm/patches/patch_vllm_source.py", "/opt/halo/patch_vllm_source.py"),
                     (f"{h}/docker/vllm/verify_image.py", "/opt/halo/verify_image.py"),
                     (f"{h}/docker/vllm/patches/verify_topp_split_guard.py", "/opt/halo/verify_topp_split_guard.py")]:
        shutil.copy(src, dst)
    shutil.copytree(f"{h}/docker/vllm/parity", "/opt/halo/parity", dirs_exist_ok=True)
    for f in glob.glob(f"{h}/docker/vllm/patches/*.py"):
        shutil.copy(f, "/opt/vllm_patches/")
    os.chmod("/opt/halo/vllm_env.sh", 0o755)


def compact(res: dict) -> dict:
    keep = ("arm", "trainer_rc", "wall_s", "server_ready_s", "trainer_s", "error", "series_error", "routes",
            "parity_probe_nats", "rl_metrics_rc", "steps_logged", "server_errors", "skipped", "samples_per_step",
            "step_log_times", "startup", "trainer_started_s", "trainer_wall_s", "cache_dir", "delta_audit")
    out = {k: res[k] for k in keep if k in res}
    if res.get("rl_metrics"):
        out["rl_metrics"] = res["rl_metrics"]
    out["rl_metrics_out"] = (res.get("rl_metrics_out") or "")[-600:]
    acc = res.get("acceptance") or []
    out["acceptance"] = acc
    ser = res.get("series") or {}
    out["series"] = ser if TARGET in VERBOSE else {
        k: v for k, v in ser.items() if k.startswith(("phase_time/", "prefetch/", "draft/", "sampling/", "completions/", "reward"))}
    if res.get("trainer_rc") != 0:
        out["trainer_tail"] = (res.get("trainer_tail") or "")[-2500:]
    return out


def emit_blob(name: str, obj: dict) -> None:
    raw = base64.b64encode(gzip.compress(json.dumps(obj, default=str).encode(), 9)).decode()
    print(f"BLOB_BEGIN {name} {len(raw)}")
    for i in range(0, len(raw), 4000):
        print(raw[i:i + 4000])
    print(f"BLOB_END {name}", flush=True)


def main() -> int:
    print(f"[hfjob] start {time.strftime('%H:%M:%S')} argv {sys.argv[1:]}", flush=True)
    setting = sys.argv[1]
    cap_min = float(sys.argv[2]) if len(sys.argv) > 2 else None
    stage()
    sys.path.insert(0, "/work/head/research/g2-poc/kit")
    import container  # noqa: PLC0415
    import e2e_common as ec  # noqa: PLC0415

    st = ec.SETTINGS[setting]
    cap = (cap_min or st["cap_min"]) * 60
    sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv; nproc; free -g | head -2; df -h /tmp | tail -1")
    sh('command -v python >/dev/null || ln -sf "$(command -v python3)" /usr/local/bin/python')
    if ec.setup_venv():
        print("SETUP_FAIL venv")
        return 1
    print(f"[hfjob] venv ready at {time.monotonic() - T0:.0f}s", flush=True)
    plan = {"setting": setting, **st, "sequence": ec.setting_sequence(st), "head": st["head"], "draft_lr": 1e-5,
            "model": st.get("model", ec.MODEL), "model_rev": st.get("model_rev", ec.MODEL_REV),
            "draft": ec.draft_spec(st["head"])}  # a setting's own model (ministral's) wins, as in g2_poc.py
    budget = cap - (time.monotonic() - T0) - 200
    print(f"[hfjob] setting {setting}: sequence {plan['sequence']} budget {budget:.0f}s", flush=True)
    orig = container.run_arm
    n_steps = plan["steps"]  # the glimmer_full* checks below: every step logged, 7 ranks x per-device batch per step
    sps = 7 * int((plan.get("data") or {}).get("per_device_train_batch_size", 4))

    def wrapped(*a, **k):
        if not setting.startswith("glimmer_full") or setting == "glimmer_fullsmoke":
            r = orig(*a, **k)
        else:
            watch = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu", "--format=csv,noheader", "-l", "45"])
            try:
                r = orig(*a, **k)
            finally:
                watch.terminate()
                watch.wait(timeout=10)
            m = r.get("rl_metrics") or {}
            mem = {n: v for n, v in r.get("series", {}).items() if n.startswith("mem/") or n == "grad_norm"}
            print("ARM", a[1], r.get("trainer_rc"), r.get("error"), r.get("parity_probe_nats"), mem, flush=True)
            raw = base64.b64encode(gzip.compress(json.dumps([m, mem, r.get("routes")], default=str).encode())).decode()
            for i in range(0, len(raw), 2000):
                print("PART", a[1], i, len(raw), raw[i:i+2000], flush=True)
            if (r.get("trainer_rc") != 0 or r.get("rl_metrics_rc") != 0 or r.get("error") or
                r.get("steps_logged") != list(range(1, n_steps + 1)) or m.get("steady_samples") != sps * (n_steps - 2) or
                m.get("gpus") != 8 or m.get("samples_per_step") != sps or r.get("parity_probe_nats") is None):
                raise RuntimeError(f"invalid {a[1]}: {r.get('rl_metrics_rc')=}, {r.get('steps_logged')=}")
        print("ROW", json.dumps(compact(r), default=str), flush=True)
        d = pathlib.Path(a[3]) / a[1]  # the arm's directory: its trainer and server logs, filtered
        for name, pat in () if TARGET not in VERBOSE else (("trainer", r"mem|peak|reserved|OOM|Traceback|Error|accept|gap|logprob"),
                          ("server", r"Traceback|ERROR|accept|Avg generation|spec|OOM|Error")):
            f = d / f"{name}.log"
            if f.exists():
                hits = [l[:400] for l in f.read_text(errors="replace").splitlines() if re.search(pat, l, re.I)]
                print(f"LOGGREP {a[1]} {name} {len(hits)} hits (last 60)\n" + "\n".join(hits[-60:]), flush=True)
        return r

    container.run_arm = wrapped
    res = container.run_setting(plan, budget, root=OUT_ROOT)
    keep = {"plan": {k: v for k, v in res["plan"].items() if k != "sequence"}, "dir": res.get("dir"),
            "elapsed_s": res.get("elapsed_s"), "error": res.get("error"), "kit_verdicts": res.get("kit_verdicts"),
            "summary": res.get("summary"), "verdict": res.get("verdict"),
            "runs": {t: compact(a) for t, a in res.get("runs", {}).items()}}
    emit_blob(setting, keep)
    print(container.render(res.get("summary") or {"arms": {}}))
    print(f"[hfjob] done at {time.monotonic() - T0:.0f}s", flush=True)
    if setting == "glimmer_fullheadline":
        v = (res.get("kit_verdicts") or {}).get("dflash_async vs plain") or {}
        checks = v.get("checks", {})
        if (len(res.get("runs", {})) != 6 or any("skipped" in r for r in res["runs"].values()) or
                len(checks) != 4 or not all(c["pass"] for c in checks.values()) or not v.get("speedup", 0) > 1):
            return 2
    if setting in ("glimmer_fullB_base", "glimmer_fullB_head") and (len(res.get("runs", {})) != 1 or any("skipped" in r for r in res["runs"].values())):
        return 2
    if setting == "glimmer_fullA_base" and (len(res.get("runs", {})) != 1 or any("skipped" in r for r in res["runs"].values())):
        return 2
    if setting in ("glimmer_fullA", "glimmer_fullB") and (len(res.get("runs", {})) != 2 or any("skipped" in r for r in res["runs"].values())):
        return 2
    if setting == "glimmer_fullauto" and (len(res.get("runs", {})) != 3 or any("skipped" in r for r in res["runs"].values())):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
