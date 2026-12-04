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
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

import modal

sys.path.insert(0, os.path.expanduser("~/fast"))  # fastmodal / fastmodal_multi: the cost meter and the GPU guards
from fastmodal_multi import cost_meter_gpus, cpu_function, h100x2_function, hourly_rate  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------
# What runs
# ---------------------------------------------------------------------------------------------------------------
HERE = pathlib.Path(__file__).resolve().parent
CORE = str(HERE.parents[1]) if len(HERE.parents) > 1 and (HERE.parents[1] / "halo").is_dir() else "/workspace"  # this checkout (branch g2-poc); in the container the file is /root/g2_poc.py
LOCAL_KIT = HERE / "kit"
# The shared definitions live beside the driver: ./kit locally, /opt/online_e2e in the container.
for _kit in (str(LOCAL_KIT), "/opt/online_e2e"):
    if os.path.isdir(_kit) and _kit not in sys.path:
        sys.path.insert(0, _kit)
from e2e_common import (  # noqa: E402
    ARM_ORDER, CONFIG, HALO_IMAGE, HEADS, KIT, MODEL, MODEL_REV, NCCL_COMPAT_STEP, PATCHES, PORT, SETTINGS, VENV_STEPS,
    VLLM_ENV, WORKSPACE, arm_overrides, arm_sequence, draft_spec, probe_report, server_cmd, setting_yaml, trainer_cmd,
)
from e2e_common import decode_bench as _decode_bench  # noqa: E402
from e2e_common import env_with as _env  # noqa: E402
from e2e_common import sh as _sh  # noqa: E402

# Container sizing (cost meter and the function spec agree).
CPU, MEM_GIB = 12, 96
# Per arm on 2026-12-02: server ready ~135 s, 10 trainer steps ~70 s with ~40 s of trainer start, ~10 s scoring.
COLD_MIN = 5  # container start, image pull from cache, model + head prefetch


def arm_minutes(steps: int) -> float:
    return (135 + 45 + 3.0 * steps + 20) / 60  # 3.0 s per step: the slowest (plain) arm's step wall, rounded up


def est_minutes(setting: dict) -> float:
    return COLD_MIN + len(arm_sequence(setting["rounds"])) * arm_minutes(setting["steps"])


def timeout_s(setting: dict) -> int:
    """Hard cap: the estimate + 35% (at least 10 min), rounded up to 5 min."""
    est = est_minutes(setting)
    return int(-(-max(est * 1.35, est + 10) // 5) * 5 * 60)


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
    return (
        image.run_commands(*VENV_STEPS[2:], NCCL_COMPAT_STEP)
        .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false"})
        # Mounted at start (no rebuild on edit): the spec-core checkout as the trainer's /workspace, this kit.
        .add_local_dir(CORE, WORKSPACE, ignore=[".git", ".ruff_cache", "**/__pycache__", ".venv"])
        .add_local_dir(LOCAL_KIT, KIT)
        .add_local_python_source("fastmodal", "fastmodal_multi")
    )


app = modal.App("online-e2e")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
image = build_image()


# ---------------------------------------------------------------------------------------------------------------
# In-container helpers
# ---------------------------------------------------------------------------------------------------------------
_ROUTE = re.compile(r'"POST (/[\w/]+) HTTP/[\d.]+" (\d{3})')
_SESSION_ROUTES = ("/start_weight_update", "/start_draft_weight_update", "/finish_weight_update")


def route_counts(log_text: str) -> dict:
    """Weight-sync calls the server answered, from uvicorn's access lines: {route: {status: n}}."""
    out: dict[str, dict[str, int]] = {}
    for route, status in _ROUTE.findall(log_text):
        if "weight" in route or route in ("/pause", "/resume"):
            out.setdefault(route, {}).setdefault(status, 0)
            out[route][status] += 1
    return out


class Poller(threading.Thread):
    """Every second: the server's draft counters and how many policy pushes it has started (its access log)."""

    def __init__(self, url: str, log_path: pathlib.Path, db):
        super().__init__(daemon=True)
        self.url, self.log_path, self.db = url, log_path, db
        self.samples: list[dict] = []
        self._halt = threading.Event()

    def sample(self) -> None:
        try:
            counters = self.db.read_spec_counters(self.url)
        except Exception:  # noqa: BLE001  (server not up or gone)
            return
        text = self.log_path.read_text(errors="replace") if self.log_path.exists() else ""
        counts = route_counts(text)
        self.samples.append({
            "t": time.time(), "counters": counters,
            "policy_pushes": sum(counts.get("/start_weight_update", {}).values()),
            "draft_pushes": sum(counts.get("/start_draft_weight_update", {}).values()),
        })

    def run(self) -> None:
        while not self._halt.wait(1.0):
            self.sample()

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=10)
        self.sample()


def acceptance_windows(samples: list[dict], db) -> list[dict]:
    """Acceptance per policy version: window p spans from the first sample that saw p pushes started to the first that
    saw p+1 (generation is paused during a push, so the counters only move under weights version p)."""
    out = []
    if not samples:
        return out
    last = max(s["policy_pushes"] for s in samples)
    for p in range(last + 1):
        start = next((s for s in samples if s["policy_pushes"] >= p), None)
        end = next((s for s in samples if s["policy_pushes"] >= p + 1), samples[-1])
        if start is None:
            continue
        acc = db.acceptance_from(start["counters"], end["counters"])
        if acc:
            out.append({"policy_version": p, **acc})
    return out


def _kill_group(proc: subprocess.Popen | None, grace: float = 60) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=grace)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


# NCCL on one host without InfiniBand: the Halo image sets NCCL_IB_DISABLE=0 / NCCL_IB_HCA=mlx5 for its clusters.
_NCCL = {"NCCL_IB_DISABLE": "1", "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,P2P,SHM,NET"}


def run_arm(arm: str, tag: str, plan: dict, out: pathlib.Path, deadline: float, config: str) -> dict:
    db = _decode_bench(WORKSPACE)
    sys.path.insert(0, f"{WORKSPACE}/scripts/benchmarks/reference")
    import rl_metrics  # noqa: PLC0415

    arm_dir = out / tag
    run_dir = arm_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    server_log, trainer_log = arm_dir / "server.log", arm_dir / "trainer.log"
    res: dict = {"arm": arm, "server_cmd": shlex.join(server_cmd(arm, plan["head"])),
                 "trainer_cmd": shlex.join(trainer_cmd(arm, plan["head"], plan["draft_lr"], str(run_dir), config))}
    print(f"[{tag}] server: {res['server_cmd']}\n[{tag}] trainer: {res['trainer_cmd']}", flush=True)
    t0 = time.monotonic()
    server = trainer = None
    poller = None
    try:
        server = subprocess.Popen(server_cmd(arm, plan["head"]), stdout=server_log.open("w"), stderr=subprocess.STDOUT,
                                  env=_env(CUDA_VISIBLE_DEVICES="0", VLLM_CACHE_ROOT="/tmp/vllm-cache", **_NCCL),
                                  start_new_session=True)
        db._wait_ready(f"http://127.0.0.1:{PORT}", server, min(900, deadline - time.monotonic() - 300))
        res["server_ready_s"] = round(time.monotonic() - t0, 1)
        poller = Poller(f"http://127.0.0.1:{PORT}", server_log, db)
        poller.start()
        trainer = subprocess.Popen(trainer_cmd(arm, plan["head"], plan["draft_lr"], str(run_dir), config),
                                   stdout=trainer_log.open("w"), stderr=subprocess.STDOUT, cwd=WORKSPACE,
                                   env=_env(CUDA_VISIBLE_DEVICES="1", PYTHONPATH=WORKSPACE, **_NCCL),
                                   start_new_session=True)
        try:
            res["trainer_rc"] = trainer.wait(timeout=max(60, deadline - time.monotonic() - 120))
        except subprocess.TimeoutExpired:
            res["trainer_rc"] = "timeout"
        res["trainer_s"] = round(time.monotonic() - t0 - res["server_ready_s"], 1)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        if poller is not None:
            poller.stop()
        _kill_group(trainer, grace=30)
        _kill_group(server)
    text = server_log.read_text(errors="replace") if server_log.exists() else ""
    res["routes"] = route_counts(text)
    res["server_errors"] = [l for l in text.splitlines() if re.search(r"Traceback|ERROR|CUDA error|NCCL WARN", l)][:20]
    res["nccl_transport"] = sorted({m for m in re.findall(r"via (\S+)", text + (trainer_log.read_text(errors="replace")
                                                                             if trainer_log.exists() else ""))})[:10]
    if poller is not None:
        res["acceptance"] = acceptance_windows(poller.samples, db)
        (arm_dir / "metrics_samples.json").write_text(json.dumps(poller.samples))
    tlog = trainer_log.read_text(errors="replace") if trainer_log.exists() else ""
    res["trainer_tail"] = tlog[-3000:]
    m = rl_metrics.PARITY_LINE.search(tlog)
    res["parity_probe_nats"] = float(m.group(1)) if m else None
    # The kit's own reading of the run (needs all max_steps logged); then the draft keys it does not read.
    scored = _sh([sys.executable, f"{WORKSPACE}/scripts/benchmarks/reference/rl_metrics.py", "grpo-online", str(run_dir),
                  "--config", config, "--gpus", "2", "--log", str(trainer_log), "--out", str(arm_dir / "result.json"),
                  "--tree", WORKSPACE], timeout=300, cwd=WORKSPACE)
    res["rl_metrics_rc"], res["rl_metrics_out"] = scored["rc"], scored["out"][-1500:]
    if (arm_dir / "result.json").exists():
        res["rl_metrics"] = json.loads((arm_dir / "result.json").read_text())
    try:
        log = rl_metrics.read_run_log(rl_metrics.require_event_file(run_dir))
        steps = sorted(log.scalars)
        res["steps_logged"] = steps
        keys = {"draft/ce", "draft/top1", "draft/scored_positions", "sampling/sampling_logp_difference/mean", "reward",
                "completions/mean_length"} | {k for s in steps for k in log.scalars[s] if k.startswith("phase_time/")}
        res["series"] = {key: [log.scalars[s].get(key) for s in steps] for key in sorted(keys)}
    except Exception as e:  # noqa: BLE001
        res["series_error"] = f"{type(e).__name__}: {e}"
    res["wall_s"] = round(time.monotonic() - t0, 1)
    return res


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


_T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57}  # two-sided 95% t quantiles by degrees of freedom


def band(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return {"n": 1, "mean": m}
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    half = _T95.get(len(xs) - 1, 2.0) * sd / len(xs) ** 0.5
    return {"n": len(xs), "mean": m, "sd": sd, "ci95": [m - half, m + half], "values": xs}


def _sps(a: dict):
    return (a.get("rl_metrics") or {}).get("samples_per_second_per_gpu")


def _gap(a: dict):
    return (a.get("rl_metrics") or {}).get("logprob_gap_window_mean")


def summary(runs: dict, steps: int) -> dict:
    """Per arm across rounds: samples/s, logprob gap, reward, acceptance per policy version; then draft vs plain."""
    by_arm: dict[str, list[dict]] = {}
    for tag, a in runs.items():
        by_arm.setdefault(tag.split("-r")[0], []).append(a)
    out: dict = {"arms": {}}
    for arm, rs in by_arm.items():
        acc_by_version: dict[int, list[float]] = {}
        for a in rs:
            for w in a.get("acceptance", []):
                acc_by_version.setdefault(w["policy_version"], []).append(w["acceptance_length"])
        out["arms"][arm] = {
            "samples_per_second_per_gpu": band([_sps(a) for a in rs]),
            "logprob_gap_window_mean": band([_gap(a) for a in rs]),
            "reward_window_mean": band([(a.get("rl_metrics") or {}).get("reward_window_mean") for a in rs]),
            "generation_length_window_mean": band([(a.get("rl_metrics") or {}).get("generation_length_window_mean")
                                                   for a in rs]),
            "acceptance_length_by_policy_version": {v: _mean(xs) for v, xs in sorted(acc_by_version.items())},
            "complete": [a.get("trainer_rc") == 0 and a.get("steps_logged") == list(range(1, steps + 1)) for a in rs],
        }
    plain = out["arms"].get("plain", {}).get("samples_per_second_per_gpu", {}).get("mean")
    for arm in ("frozen", "online"):
        m = out["arms"].get(arm, {}).get("samples_per_second_per_gpu", {}).get("mean")
        if plain and m:
            out[f"speedup {arm} / plain"] = m / plain
    for arm in ("frozen", "online"):
        acc = out["arms"].get(arm, {}).get("acceptance_length_by_policy_version", {})
        vs = sorted(acc)
        if len(vs) >= 6:
            out[f"{arm} acceptance first3 -> last3"] = [_mean([acc[v] for v in vs[:3]]), _mean([acc[v] for v in vs[-3:]])]
    return out


def verdict(runs: dict, steps: int) -> dict:
    """The G2 pass criteria, each with the numbers it was decided on (first round of each arm, plus the summary)."""
    v: dict = {}
    for tag, a in runs.items():
        v[f"{tag}: all {steps} steps"] = {"pass": a.get("trainer_rc") == 0 and
                                          a.get("steps_logged") == list(range(1, steps + 1)),
                                          "rc": a.get("trainer_rc"), "steps": a.get("steps_logged")}
    first = {}
    for tag, a in runs.items():
        first.setdefault(tag.split("-r")[0], a)
    plain, online, frozen = first.get("plain", {}), first.get("online", {}), first.get("frozen", {})
    if plain and online:
        p, o = plain.get("parity_probe_nats"), online.get("parity_probe_nats")
        tol = None if p is None else max(0.5 * p, 0.01)
        v["parity probe online vs plain"] = {"plain": p, "online": o, "frozen": frozen.get("parity_probe_nats"),
                                             "tolerance": tol,
                                             "pass": None if None in (p, o) else abs(o - p) <= tol}
        sys.path.insert(0, f"{WORKSPACE}/scripts/benchmarks/reference")
        import rl_metrics  # noqa: PLC0415

        gp = [_gap(a) for t, a in runs.items() if t.startswith("plain") and _gap(a) is not None]
        go = [_gap(a) for t, a in runs.items() if t.startswith("online") and _gap(a) is not None]
        if gp and go:
            v["sampling_logp_difference online vs plain (kit check_logprob_gap)"] = {
                **rl_metrics.check_logprob_gap(gp, go), "plain": gp, "online": go}
    if online:
        s = online.get("series", {})
        ce, top1 = s.get("draft/ce") or [], s.get("draft/top1") or []
        if len(ce) >= 6:
            v["draft/ce falls"] = {"first3": _mean(ce[:3]), "last3": _mean(ce[-3:]), "pass": _mean(ce[-3:]) < _mean(ce[:3])}
            v["draft/top1 rises"] = {"first3": _mean(top1[:3]), "last3": _mean(top1[-3:]),
                                     "pass": _mean(top1[-3:]) > _mean(top1[:3])}
        routes = online.get("routes", {})
        pol = routes.get("/start_weight_update", {})
        drf = routes.get("/start_draft_weight_update", {})
        fin = routes.get("/finish_weight_update", {})
        n_pol, n_drf = sum(pol.values()), sum(drf.values())
        v["every draft session finishes"] = {
            "policy_starts": pol, "draft_starts": drf, "finishes": fin, "pass": n_drf > 0 and n_drf == n_pol and
            set(pol) == set(drf) == set(fin) == {"200"} and fin.get("200") == n_pol + n_drf}
    v["ALL"] = all(x.get("pass") is True for x in v.values() if isinstance(x, dict))
    return v


def _e2e(plan: dict, budget_s: float) -> dict:
    t_start = time.monotonic()
    deadline = t_start + budget_s
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = pathlib.Path(f"/cache/g2_poc/{plan['setting']}-{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    config = str(out / "config.yaml")
    pathlib.Path(config).write_text(setting_yaml(pathlib.Path(CONFIG).read_text(), plan["policy_lr"], plan["steps"]))
    result: dict = {"plan": plan, "dir": str(out), "runs": {}}
    result["host"] = {k: _sh(c, 60) for k, c in {
        "gpus": "nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv",
        "topo": "nvidia-smi topo -m", "shm": "df -h /dev/shm", "cpu": "nproc; free -g"}.items()}
    result["nccl"] = {"trainer": _sh("python3 /opt/halo/nccl_pin.py /opt/halo/uv.lock --verify", 120),
                      "server": _sh(f"{VLLM_ENV} python /opt/halo/nccl_pin.py /opt/halo/uv.lock --verify", 120)}
    head_model, head_rev = HEADS[plan["head"]]
    result["prefetch"] = _sh([sys.executable, "-c",
                              "import sys; from huggingface_hub import snapshot_download as s; "
                              "[s(r, revision=v) for r, v in zip(sys.argv[1::2], sys.argv[2::2])]",
                              MODEL, MODEL_REV, head_model, head_rev], 900)
    hf_cache.commit()
    print(json.dumps({k: v["rc"] for k, v in {**result["host"], **result["nccl"], "prefetch": result["prefetch"]}.items()}),
          flush=True)
    need = arm_minutes(plan["steps"]) * 60 + 120
    for arm, rnd in plan["sequence"]:
        tag = f"{arm}-r{rnd}"
        left = deadline - time.monotonic()
        if left < need:
            result["runs"][tag] = {"skipped": f"{left:.0f}s left, an arm needs ~{need:.0f}s"}
            continue
        print(f"=== {tag} ({left:.0f}s left)", flush=True)
        result["runs"][tag] = run_arm(arm, tag, plan, out, deadline, config)
        (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
        hf_cache.commit()
    ran = {t: a for t, a in result["runs"].items() if "skipped" not in a}
    result["summary"] = summary(ran, plan["steps"])
    result["verdict"] = verdict(ran, plan["steps"])
    result["elapsed_s"] = round(time.monotonic() - t_start, 1)
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    hf_cache.commit()
    return result


# One Modal function per setting, since the hard timeout is fixed at decoration. The inner budget kills every child
# 150 s before Modal's timeout.
_REF_T, _DRIFT_T = timeout_s(SETTINGS["ref"]), timeout_s(SETTINGS["drift"])


@h100x2_function(app, timeout=_REF_T, image=image, volumes={"/cache": hf_cache}, cpu=CPU, memory=MEM_GIB * 1024)
def e2e_ref(plan: dict) -> dict:
    return _e2e(plan, _REF_T - 150)


@h100x2_function(app, timeout=_DRIFT_T, image=image, volumes={"/cache": hf_cache}, cpu=CPU, memory=MEM_GIB * 1024)
def e2e_drift(plan: dict) -> dict:
    return _e2e(plan, _DRIFT_T - 150)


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
    if setting not in SETTINGS or head not in HEADS:
        raise SystemExit(f"setting from {sorted(SETTINGS)}, head from {sorted(HEADS)}")
    st = SETTINGS[setting]
    return {"setting": setting, **st, "sequence": arm_sequence(st["rounds"]), "head": head, "draft_lr": draft_lr,
            "model": MODEL, "model_rev": MODEL_REV, "draft": draft_spec(head)}


def print_plan(setting: str, head: str, draft_lr: float) -> dict:
    plan = _plan(setting, head, draft_lr)
    rate = hourly_rate(2, CPU, MEM_GIB)
    est, cap = est_minutes(plan), timeout_s(plan) / 60
    print(json.dumps({k: v for k, v in plan.items() if k != "sequence"}, indent=1))
    print("sequence:", " ".join(f"{a}-r{r}" for a, r in plan["sequence"]))
    for arm in ARM_ORDER:
        print(f"[{arm}] server:  {shlex.join(server_cmd(arm, head, CORE))}")
        print(f"[{arm}] trainer: {shlex.join(trainer_cmd(arm, head, draft_lr, '/cache/g2_poc/<stamp>/' + arm + '/run', '<dir>/config.yaml'))}")
    print(f"expected: ~{est:.0f} min -> ~${est / 60 * rate:.2f}; worst case (hard timeout) {cap:.0f} min -> "
          f"${cap / 60 * rate:.2f}  (2x H100 + {CPU} cores + {MEM_GIB} GiB at ${rate:.2f}/h)")
    return plan


@app.local_entrypoint()
def main(go: bool = False, setting: str = "ref", head: str = "taobao", draft_lr: float = 1e-5):
    plan = print_plan(setting, head, draft_lr)
    if not go:
        print("dry run only: add --go to launch (2x H100, paid; needs Ben's OK)")
        return
    fn = {"ref": e2e_ref, "drift": e2e_drift}[setting]
    with cost_meter_gpus(f"g2-poc {setting} head={head} lr={draft_lr:g}", gpus=2, cpu=CPU, mem_gib=MEM_GIB):
        res = fn.remote(plan)
    path = HERE / f"g2_poc_{setting}_result_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"summary": res.get("summary"), "verdict": res.get("verdict")}, indent=1, default=str))
    print("saved", path, "| volume dir", res.get("dir"))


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
    print("dry run only: `modal run g2_poc.py::main --setting <s> --go` launches (2x H100, paid; needs Ben's OK)")
