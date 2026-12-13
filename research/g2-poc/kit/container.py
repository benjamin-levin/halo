"""The G2 PoC's in-container side: one server + trainer launch per arm, the server's draft counters per policy
version, the kit's reading of each run, the analysis and the pass criteria. Standard library + the kit only (no
Modal), so the local Docker probe imports and checks it at the container's own paths (/opt/online_e2e, /workspace)."""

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

from analyze import analyze, render  # noqa: F401  (render: the driver prints with it)
from e2e_common import (
    ENTRY_CONFIG, ENTRY_DRAFT, entry_cmd, entry_tree, KIT, HEADS, MODEL, MODEL_REV, PORT, VLLM_ENV, WORKSPACE, arm_minutes, server_cmd, setting_config_text,
    trainer_cmd, CONVERT_HEADS, plan_server, plan_entry_cmd, trainer_devices, trainer_gpus,
)
from e2e_common import decode_bench as _decode_bench
from e2e_common import env_with as _env
from e2e_common import sh as _sh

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


def cache_dir(plan: dict, tag: str) -> str:
    """The server's compile-cache root for one launch. Our own harness only (the judges' rerun is cold). G2_CACHE_ROOT
    (a persistent mount of a job, e.g. an HF Jobs bucket) wins; else without plan["persist_cache"] a fresh local
    directory, as before; "shared": one directory on the hf-cache volume for every launch, so a repeat launch skips
    torch.compile; "per_arm": one per arm, so an arm's first launch is cold."""
    mode = plan.get("persist_cache")
    root = os.environ.get("G2_CACHE_ROOT") or (f"/cache/vllm-cache/{plan.get('persist_cache_key', 'v1')}" if mode else "")
    if not root:
        return "/tmp/vllm-cache"
    return f"{root}/{tag.rsplit('-r', 1)[0]}" if mode == "per_arm" else root


def cache_env(root: str) -> dict:
    """VLLM_CACHE_ROOT (torch.compile artifacts, AOT functions) plus the Triton kernel cache beside it."""
    return {"VLLM_CACHE_ROOT": root, "TRITON_CACHE_DIR": f"{root}/triton"}


def startup_timings(server_text: str) -> dict:
    """What the server's start spent its time on, from its log (vLLM 0.32.0's own lines)."""
    out: dict = {}
    for key, pat in {"torch_compile_s": r"torch\.compile took ([\d.]+) s in total",
                     "weights_s": r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds",
                     "init_engine_s": r"init engine .*? took ([\d.]+) s",
                     "compile_cache_hits": r"(Directly load the compiled graph|Loading AOT compiled function)"}.items():
        found = re.findall(pat, server_text)
        out[key] = ([float(x) for x in found] if key != "compile_cache_hits" else len(found))
    out["graph_capture_s"] = [int(x) for x in re.findall(r"Graph capturing finished in (\d+) secs", server_text)]
    out["graph_sizes"] = re.findall(r"Capturing CUDA graphs \(PIECEWISE\):\s+\d+%\|[^|]*\| \d+/(\d+)", server_text)[:1]
    return out


def run_arm(arm: str, tag: str, plan: dict, out: pathlib.Path, deadline: float, config: str) -> dict:
    db = _decode_bench(WORKSPACE)
    sys.path.insert(0, f"{WORKSPACE}/scripts/benchmarks/reference")
    import rl_metrics  # noqa: PLC0415

    arm_dir = out / tag
    run_dir = arm_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    server_log, trainer_log = arm_dir / "server.log", arm_dir / "trainer.log"
    # The entry setting: the submission's launch line on the arm's tree, scored by the base tree's rl_metrics.py.
    entry_config = plan.get("entry_config", ENTRY_CONFIG)
    specs = plan.get("arm_specs")
    tree, tree_env = entry_tree(arm, plan.get("entry_draft", ENTRY_DRAFT), specs) if plan.get("entry") else (WORKSPACE, {})
    # The server's arm and head: an arm_specs arm drafts with its own head (no head: a plain server).
    arm_spec = specs[arm] if specs else {}
    srv_arm, srv_head = ((("plain", plan["head"]) if not specs[arm]["server"] else (arm, specs[arm]["server"]))
                         if specs else (arm, plan["head"]))
    scorer, score_config = (f"{entry_tree('plain')[0]}/scripts/benchmarks/reference/rl_metrics.py",
                            f"{tree}/{entry_config}") if plan.get("entry") else (
        f"{WORKSPACE}/scripts/benchmarks/reference/rl_metrics.py", config)
    tcmd = plan_entry_cmd(plan, str(run_dir)) if plan.get("entry") else trainer_cmd(arm, plan["head"], plan["draft_lr"],
                                                                     str(run_dir), config)
    if not plan.get("entry") and arm in ("online", "online_inline"):
        tcmd += list(plan.get("draft_extra", ()))  # e.g. the entry's push every 2
    res: dict = {"arm": arm, "tree": tree, "env": tree_env, "server_cmd": shlex.join(server_cmd(srv_arm, srv_head, max_len=plan.get("server_max_len", 2048), **plan_server(plan, arm_spec), spec_extra=arm_spec.get("spec_extra"))),
                 "trainer_cmd": shlex.join(tcmd)}
    print(f"[{tag}] server: {res['server_cmd']}\n[{tag}] trainer: {res['trainer_cmd']}", flush=True)
    t0 = time.monotonic()
    server = trainer = None
    poller = None
    try:
        snap_env = {}
        if plan.get("snapshot_steps") and arm != "online":
            tcmd += ["--save_strategy=no"]  # a live comparison arm: nothing to snapshot
        if plan.get("snapshot_steps") and arm == "online":
            # The replay's training pass: the same trainer under kit/snapshot_train.py, which saves the online head
            # pushed with each snapshotted policy step.
            tcmd = [KIT + "/snapshot_train.py" if c == "scripts/training/grpo/online.py" else c for c in tcmd]
            head_model, head_rev = HEADS[plan["head"]]
            snap_env = {"G2_DRAFT_WINDOW": str(plan.get("draft_window", 0)),
                        "G2_SNAP_STEPS": ",".join(str(x) for x in plan["snapshot_steps"]),
                        "G2_SNAP_DIR": str(arm_dir / "heads"), "G2_HEAD": head_model, "G2_HEAD_REV": head_rev}
        res["trainer_cmd"] = shlex.join(tcmd)
        res["cache_dir"] = cache_dir(plan, tag)
        server = subprocess.Popen(server_cmd(srv_arm, srv_head, max_len=plan.get("server_max_len", 2048), **plan_server(plan, arm_spec), spec_extra=arm_spec.get("spec_extra")),
                                  stdout=server_log.open("w"), stderr=subprocess.STDOUT,
                                  env=_env(CUDA_VISIBLE_DEVICES="0", **cache_env(res["cache_dir"]), **_NCCL,
                                           **arm_spec.get("server_env", {})),
                                  start_new_session=True)
        # The trainer starts beside the server (other GPU), not after it: Halo's startup preflight polls the server's
        # liveness route up to vllm_server_timeout before its first request or NCCL group.
        trainer = subprocess.Popen(tcmd, stdout=trainer_log.open("w"), stderr=subprocess.STDOUT, cwd=tree,
                                   env=_env(CUDA_VISIBLE_DEVICES=trainer_devices(plan), PYTHONPATH=tree, **_NCCL, **snap_env,
                                            **tree_env),
                                   start_new_session=True)
        res["trainer_started_s"] = round(time.monotonic() - t0, 1)
        db._wait_ready(f"http://127.0.0.1:{PORT}", server, min(900, deadline - time.monotonic() - 300))
        res["server_ready_s"] = round(time.monotonic() - t0, 1)
        poller = Poller(f"http://127.0.0.1:{PORT}", server_log, db)
        poller.start()
        try:
            res["trainer_rc"] = trainer.wait(timeout=max(60, deadline - time.monotonic() - 120))
        except subprocess.TimeoutExpired:
            res["trainer_rc"] = "timeout"
        res["trainer_s"] = round(time.monotonic() - t0 - res["server_ready_s"], 1)  # after the server was ready
        res["trainer_wall_s"] = round(time.monotonic() - t0, 1)  # from the joint start
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        if poller is not None:
            poller.stop()
        _kill_group(trainer, grace=30)
        _kill_group(server)
    text = server_log.read_text(errors="replace") if server_log.exists() else ""
    res["startup"] = startup_timings(text)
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
    res["delta_audit"] = re.findall(r"Delta weight-push audit: .*", tlog)[-8:]
    res["shape_warmup"] = re.findall(r"HALO shape warm-up: .*", tlog)[-2:]
    # The kit's own reading of the run (needs all max_steps logged); then the draft keys it does not read.
    scored = _sh([sys.executable, scorer, "grpo-online", str(run_dir),
                  "--config", score_config, "--gpus", str(trainer_gpus(plan) + 1), "--log", str(trainer_log), "--out",
                  str(arm_dir / "result.json"), "--tree", tree], timeout=300, cwd=tree)
    res["rl_metrics_rc"], res["rl_metrics_out"] = scored["rc"], scored["out"][-1500:]
    if (arm_dir / "result.json").exists():
        res["rl_metrics"] = json.loads((arm_dir / "result.json").read_text())
        res["rl_metrics_file"] = str(arm_dir / "result.json")
    try:
        log = rl_metrics.read_run_log(rl_metrics.require_event_file(run_dir))
        steps = sorted(log.scalars)
        res["steps_logged"] = steps
        keys = {"draft/ce", "draft/top1", "draft/scored_positions", "draft/finish_s", "sampling/sampling_logp_difference/mean", "reward"} | {
            k for s in steps for k in log.scalars[s] if k.startswith(("phase_time/", "completions/", "prefetch/", "sampling/", "mem/")) or k == "grad_norm"}
        res["series"] = {key: [log.scalars[s].get(key) for s in steps] for key in sorted(keys)}
        # The event clock per step, so a run that stopped early still yields step walls (rl_metrics refuses it).
        res["step_log_times"] = [log.log_times.get(s) for s in steps]
        res["samples_per_step"] = (_samples_per_step(config) or 0) * trainer_gpus(plan) or None
    except Exception as e:  # noqa: BLE001
        res["series_error"] = f"{type(e).__name__}: {e}"
    res["wall_s"] = round(time.monotonic() - t0, 1)
    return res


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _samples_per_step(config: str) -> int | None:
    """per_device_train_batch_size x gradient_accumulation_steps of the config (one rank's share)."""
    keys = {}
    for line in pathlib.Path(config).read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("per_device_train_batch_size", "gradient_accumulation_steps"):
            keys[key] = int(value.split("#")[0].strip())
    return keys.get("per_device_train_batch_size", 0) * keys.get("gradient_accumulation_steps", 1) or None


def _gap(a: dict):
    return (a.get("rl_metrics") or {}).get("logprob_gap_window_mean")


def summary(runs: dict) -> dict:
    """The analysis (kit/analyze.py): normalized rates, bands over rounds, acceptance slopes."""
    return analyze({"runs": runs})


def verdict(runs: dict, steps: int, push_every: int = 1) -> dict:
    """The G2 pass criteria, each with the numbers it was decided on (first round of each arm, plus the summary)."""
    v: dict = {}
    for tag, a in runs.items():
        v[f"{tag}: all {steps} steps"] = {"pass": a.get("trainer_rc") == 0 and
                                          a.get("steps_logged") == list(range(1, steps + 1)),
                                          "rc": a.get("trainer_rc"), "steps": a.get("steps_logged")}
    first = {}
    for tag, a in runs.items():
        first.setdefault(tag.rsplit("-r", 1)[0], a)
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
            "policy_starts": pol, "draft_starts": drf, "finishes": fin, "push_every": push_every,
            "pass": n_drf > 0 and n_drf == -(-n_pol // push_every) and
            set(pol) == set(drf) == set(fin) == {"200"} and fin.get("200") == n_pol + n_drf}
    v["ALL"] = all(x.get("pass") is True for x in v.values() if isinstance(x, dict))
    return v


_JUDGE = (
    "import json, sys; from scripts.benchmarks.reference import judging; pairs = json.loads(sys.argv[1]); "
    "load = lambda fs: [{**json.load(open(f)), 'result_file': f} for f in fs]; "
    "print(json.dumps({k: judging.judge_rl_point(load(b), load(h), 'samples', "
    "['workload', 'reward', 'logprob_gap', 'generation_length']) for k, (b, h) in pairs.items()}, default=str))"
)


def entry_verdicts(runs: dict, judge_pairs: tuple = (("plain", "online"), ("plain", "frozen"), ("frozen", "online"))) -> dict:
    """The kit's own RL verdict (the base tree's judging.judge_rl_point, the rl row's four checks) for each pair of
    entry arms, over the launches that scored."""
    files = {arm: [a["rl_metrics_file"] for t, a in runs.items() if t.startswith(arm + "-") and a.get("rl_metrics_file")]
             for arm in {a for pair in judge_pairs for a in pair}}
    pairs = {f"{h} vs {b}": (files[b], files[h]) for b, h in judge_pairs
             if files[b] and len(files[b]) == len(files[h])}
    base = entry_tree("plain")[0]
    r = _sh([sys.executable, "-c", _JUDGE, json.dumps(pairs)], timeout=300, cwd=base, env=_env(PYTHONPATH=base))
    try:
        return json.loads(r["out"].strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": r}


def rep4(text: str) -> float:
    """Share of a text's word 4-grams that repeat an earlier one (0 = none; a "wait wait ..." loop ~1)."""
    words = text.split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def completion_check(run_dir: pathlib.Path, show_steps=(1, 15, 30)) -> dict:
    """From the trainer's logged completions: each step's mean 4-gram repetition, and two completions at a few early
    steps printed to the job log, so a degenerate policy shows in the run itself."""
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415
    except ImportError as e:
        return {"error": str(e)}
    out: dict = {"rep4_per_step": {}, "samples": {}}
    for path in sorted((run_dir / "completions").glob("completions_*.parquet")):
        rows = pq.read_table(path).to_pylist()
        if not rows:
            continue
        step = int(rows[0].get("step") or path.stem.rsplit("_", 1)[-1])
        texts = [str(r.get("completion")) for r in rows]
        out["rep4_per_step"][step] = sum(rep4(t) for t in texts) / len(texts)
        if step in show_steps:
            out["samples"][step] = [t[:400] + (" ... " + t[-200:] if len(t) > 600 else "") for t in texts[:2]]
            for t in out["samples"][step]:
                print(f"[completions step {step}] {t!r}", flush=True)
    reps = list(out["rep4_per_step"].values())
    if reps:
        print(f"[completions] rep4 first 10 steps {sum(reps[:10]) / len(reps[:10]):.3f}, last 10 "
              f"{sum(reps[-10:]) / len(reps[-10:]):.3f}", flush=True)
    return out


def replay_snapshots(plan: dict, out: pathlib.Path, tag: str) -> dict[int, dict]:
    """Step -> {model, head}: step 0 is the release (with the frozen head as its online head), each later step the
    trainer's checkpoint-<step> and the head saved at that step's push. Steps whose files are missing are left out."""
    snaps: dict[int, dict] = {0: {"model": MODEL}}
    run_dir, heads = out / tag / "run", out / tag / "heads"
    for step in plan["snapshot_steps"]:
        ckpt, head = run_dir / f"checkpoint-{step}", heads / f"head-{step}"
        if (ckpt / "config.json").exists() and (head / "model.safetensors").exists():
            snaps[step] = {"model": str(ckpt), "head": str(head),
                           "plain": step in plan.get("replay_plain_steps", plan["snapshot_steps"])}
    return snaps


def _replay(plan: dict, out: pathlib.Path, ran: dict, deadline: float) -> dict:
    import replay  # noqa: PLC0415

    tag = next((t for t in ran if t.startswith("online")), None)
    if tag is None:
        return {"error": "no online run to replay"}
    snaps = replay_snapshots(plan, out, tag)
    max_tokens = int(plan["data"].get("max_completion_length", 512))
    print(f"=== replay of {tag}: snapshots {sorted(snaps)} ({deadline - time.monotonic():.0f}s left)", flush=True)
    extra = {}
    if plan.get("replay_sets"):
        d = plan["longdoc"]["dir"]
        extra = {"sets": [{"name": str(b), "path": f"{d}/replay_{b}.jsonl", "rounds": n} for b, n in plan["replay_sets"]],
                 "system": plan["replay_system"], "max_len": plan["replay_max_len"]}
    return {"snapshots": snaps, **replay.run(snaps, plan["head"], out / "replay", max_tokens, deadline, **extra)}


def run_clean_replay(plan: dict, budget_s: float, commit=lambda: None, root: str = "/cache/g2_poc") -> dict:
    """Replay-only on one GPU (kit/clean_replay.py) over an earlier run's snapshots: prefill, then decode timed alone."""
    import clean_replay  # noqa: PLC0415
    from longdoc_report import report  # noqa: PLC0415

    t_start = time.monotonic()
    deadline = t_start + budget_s
    out = pathlib.Path(f"{root}/{plan['setting']}-{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    src = pathlib.Path(plan["replay_source"])
    snaps: dict[int, dict] = {0: {"model": MODEL, "plain": True}}
    for step in plan["snapshot_steps"]:
        ckpt, head = src / "run" / f"checkpoint-{step}", src / "heads" / f"head-{step}"
        if (ckpt / "config.json").exists() and (head / "model.safetensors").exists():
            snaps[step] = {"model": str(ckpt), "head": str(head), "plain": step in plan["replay_plain_steps"]}
    d = plan["longdoc"]["dir"]
    sets = [{"name": str(b), "path": f"{d}/replay_{b}.jsonl", "rounds": n, "prompts_per_round": k}
            for b, n, k in plan["replay_sets"]]
    print(f"=== clean replay of {src}: snapshots {sorted(snaps)} ({budget_s:.0f}s budget)", flush=True)
    result: dict = {"plan": plan, "dir": str(out), "snapshots": snaps}
    result["prefetch"] = _sh([sys.executable, "-c", "import sys; from huggingface_hub import snapshot_download as s; "
                              "[s(r, revision=v) for r, v in zip(sys.argv[1::2], sys.argv[2::2])]",
                              MODEL, MODEL_REV, *HEADS[plan["head"]]], 900)
    result["replay"] = clean_replay.run(snaps, plan["head"], out / "replay", plan["max_tokens"], deadline, sets,
                                        plan["replay_system"], plan["replay_max_len"])
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    commit()
    try:
        result["report"] = report(result)
    except Exception as e:  # noqa: BLE001
        result["report_error"] = f"{type(e).__name__}: {e}"
    result["elapsed_s"] = round(time.monotonic() - t_start, 1)
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    commit()
    return result


def build_longdoc(plan: dict, commit=lambda: None) -> dict:
    """The long-document dataset on the volume (deterministic; built once, reused by later runs)."""
    spec = plan["longdoc"]
    done = pathlib.Path(spec["dir"]) / "DONE"
    if done.exists():
        return {"cached": done.read_text().strip()}
    r = _sh([sys.executable, f"{KIT}/longdoc_data.py", spec["dir"], "--train-per-bucket", str(spec["train_per_bucket"]),
             "--replay-per-bucket", str(spec["replay_per_bucket"])], 1800)
    print(r["out"][-2000:], flush=True)
    commit()
    return {"rc": r["rc"], "out": r["out"][-3000:]}


def run_setting(plan: dict, budget_s: float, commit=lambda: None, root: str = "/cache/g2_poc") -> dict:
    """Every arm of ``plan`` in order inside one container, each server + trainer launch bounded by ``budget_s``;
    ``commit`` persists the output volume after each arm."""
    t_start = time.monotonic()
    deadline = t_start + budget_s
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = pathlib.Path(f"{root}/{plan['setting']}-{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    if plan.get("longdoc"):
        longdoc = build_longdoc(plan, commit)
    config = str(out / "config.yaml")
    pathlib.Path(config).write_text(setting_config_text(plan))
    result: dict = {"plan": plan, "dir": str(out), "runs": {}}
    if plan.get("longdoc"):
        result["longdoc"] = longdoc
    result["host"] = {k: _sh(c, 60) for k, c in {
        "gpus": "nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv",
        "topo": "nvidia-smi topo -m", "shm": "df -h /dev/shm", "cpu": "nproc; free -g"}.items()}
    result["nccl"] = {"trainer": _sh("python3 /opt/halo/nccl_pin.py /opt/halo/uv.lock --verify", 120),
                      "server": _sh(f"{VLLM_ENV} python /opt/halo/nccl_pin.py /opt/halo/uv.lock --verify", 120)}
    for name in plan.get("convert_heads", ()):  # a public head renamed to vLLM's layout on the volume, once
        if not os.path.exists(f"{HEADS[name][0]}/model.safetensors"):
            result[f"convert_{name}"] = _sh([sys.executable, f"{WORKSPACE}/{CONVERT_HEADS[name]}", HEADS[name][0]], 900,
                                            cwd=WORKSPACE, env=_env(PYTHONPATH=WORKSPACE))
            print(result[f"convert_{name}"]["out"][-1500:], flush=True)
            commit()
    private = sorted({HEADS[sp["server"]][0] for sp in (plan.get("arm_specs") or {}).values()
                      if sp["server"] and not HEADS[sp["server"]][1]})
    for d in private:  # the private head on the volume: fail before any arm launches
        if not os.path.exists(f"{d}/model.safetensors"):
            result["error"] = f"missing private head {d}"
            return result
    head_model, head_rev = HEADS[plan["head"]]
    # The served release's HF files (not a Mistral release's duplicate consolidated.safetensors) and a Hub head; a head
    # on the volume (no revision) is already there.
    result["prefetch"] = _sh([sys.executable, "-c",
                              "import sys; from huggingface_hub import snapshot_download as s; "
                              "[s(r, revision=v, ignore_patterns=['consolidated*']) "
                              "for r, v in zip(sys.argv[1::2], sys.argv[2::2])]",
                              plan.get("model", MODEL), plan.get("model_rev", MODEL_REV),
                              *((head_model, head_rev) if head_rev else ())], 900)
    commit()
    print(json.dumps({k: v["rc"] for k, v in {**result["host"], **result["nccl"], "prefetch": result["prefetch"]}.items()}),
          flush=True)
    if plan.get("setting") in ("glimmer_fullheadline", "glimmer_fullauto") and any(x["rc"] for x in [result["prefetch"], *result["nccl"].values()]):
        raise RuntimeError("prefetch or NCCL check failed")
    need = arm_minutes(plan) * 60 + 120
    for arm, rnd in plan["sequence"]:
        tag = f"{arm}-r{rnd}"
        left = deadline - time.monotonic()
        if left < need:
            result["runs"][tag] = {"skipped": f"{left:.0f}s left, an arm needs ~{need:.0f}s"}
            continue
        print(f"=== {tag} ({left:.0f}s left)", flush=True)
        result["runs"][tag] = run_arm(arm, tag, plan, out, deadline, config)
        if plan.get("completion_check", plan.get("snapshot_steps")):
            result["runs"][tag]["completion_check"] = completion_check(out / tag / "run")
        (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
        commit()
        if plan.get("snapshot_steps") and arm == "online" and "replay" not in result:
            # The replay right after the snapshotted run: it is the headline, so a later live arm cannot crowd it out.
            ran = {t: a for t, a in result["runs"].items() if "skipped" not in a}
            result["replay"] = _replay(plan, out, ran, deadline)
            (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
            commit()
    ran = {t: a for t, a in result["runs"].items() if "skipped" not in a}
    if plan.get("entry"):
        result["kit_verdicts"] = entry_verdicts(ran, *([tuple(map(tuple, plan["judge_pairs"]))] if plan.get("judge_pairs") else []))
    result["summary"] = summary(ran)
    result["verdict"] = verdict(ran, plan["steps"], plan.get("push_every", 1))
    result["elapsed_s"] = round(time.monotonic() - t_start, 1)
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    commit()
    return result
