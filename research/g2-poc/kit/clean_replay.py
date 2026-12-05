"""Clean decode-speed replay on ONE GPU: per round, prefill first, then time decode alone.

``cached`` (the plan): the server runs with prefix caching on. A round first sends its requests with ``max_tokens 1``
(their prompts' KV lands in the prefix cache), then the same requests in full: their prefill is a cache hit, every
request is admitted at once (rounds are sized to the KV: 16 sequences at 4K/16K, 8 at 32K), so the decode steps carry
no other request's prefill. Measured per round from the server's counters, decode phase only: acceptance length,
decode ms per token (request decode time / tokens), ms per verify step, and the prefix-cache hit rate of the timed
pass, which shows the isolation held.

``sequential`` (the fallback, chosen inside the same launch, so the container is never wasted): if the server refuses
to start with prefix caching beside the draft, it is relaunched without it; if the cache does not hit (under 50% of
the timed pass's prompt tokens), the launch switches. Requests then run one at a time (batch 1): no prefill ever
overlaps a decode, at the cost of measuring batch-1 decode rather than the rollout batch.

Output has replay.run's shape (``launches`` with ``sets`` of rounds), so longdoc_report.py reads it unchanged.
"""

from __future__ import annotations

import copy
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from e2e_common import WORKSPACE, env_with
from replay import SAMPLES, SYSTEM, load_prompts, mode_draft, plan_launches, server_args

_CACHE = re.compile(r"^vllm:prefix_cache_(queries|hits)(?:_total)?(?:\{[^}]*\})?\s+(\S+)", re.MULTILINE)
SEQUENTIAL_REQUESTS = 4  # per set in the fallback: 4 prompts x 1 sample, batch 1


def requests_for(prompts: list[str], index: int, per_round: int, max_tokens: int, system: str,
                 seed_base: int = 1000) -> list[dict]:
    out = []
    for p in range(index * per_round, (index + 1) * per_round):
        for j in range(SAMPLES):
            out.append({"model": "policy", "temperature": 1.0, "top_p": 1.0, "max_tokens": max_tokens, "n": 1,
                        "seed": seed_base + p * SAMPLES + j,
                        "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": prompts[p % len(prompts)]}]})
    return out


def cache_counters(url: str) -> dict[str, float]:
    import urllib.request

    with urllib.request.urlopen(f"{url}/metrics", timeout=30) as reply:
        text = reply.read().decode()
    out: dict[str, float] = {}
    for kind, value in _CACHE.findall(text):
        out[kind] = out.get(kind, 0.0) + float(value)
    return out


def _send_all(url: str, requests: list[dict], db) -> list[dict]:
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        return list(pool.map(lambda r: db._http_json(f"{url}/v1/chat/completions", r, timeout=900), requests))


def _measure(url: str, run, db) -> dict:
    """``run()`` sends requests and returns the replies; the counters bracket it."""
    before, cache_before = db.read_spec_counters(url), cache_counters(url)
    started = time.perf_counter()
    replies = run()
    seconds = time.perf_counter() - started
    after, cache_after = db.read_spec_counters(url), cache_counters(url)
    lengths = [int(r["usage"]["completion_tokens"]) for r in replies]
    acc, lat = db.acceptance_from(before, after), db.latency_from(before, after)
    queries = cache_after.get("queries", 0.0) - cache_before.get("queries", 0.0)
    hits = cache_after.get("hits", 0.0) - cache_before.get("hits", 0.0)
    return {"seconds": seconds, "tokens": sum(lengths), "max_len": max(lengths), "mean_len": sum(lengths) / len(lengths),
            "acceptance_length": acc.get("acceptance_length"), "per_position": acc.get("per_position"),
            "server_itl_ms": lat.get("server_itl_ms"), "decode_ms_per_token": lat.get("decode_ms_per_token"),
            "cache_hit_rate": hits / queries if queries else None,
            "clipped": sum(1 for r in replies if r["choices"][0].get("finish_reason") == "length") / len(replies)}


def round_cached(url: str, requests: list[dict], db) -> dict:
    primer = [{**copy.deepcopy(r), "max_tokens": 1} for r in requests]
    _send_all(url, primer, db)  # prefill only: the prompts' KV lands in the prefix cache
    return {"mode": "cached", **_measure(url, lambda: _send_all(url, requests, db), db)}


def round_sequential(url: str, requests: list[dict], db) -> dict:
    return {"mode": "sequential", **_measure(
        url, lambda: [db._http_json(f"{url}/v1/chat/completions", r, timeout=900) for r in requests], db)}


def _start(cmd: list[str], gpu: int, log: Path) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True,
                            env=env_with(CUDA_VISIBLE_DEVICES=str(gpu), VLLM_CACHE_ROOT=f"/tmp/vllm-cache-{gpu}"))


def _stop(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def with_prefix_cache(cmd: list[str]) -> list[str]:
    return [("--enable-prefix-caching" if c == "--no-enable-prefix-caching" else c) for c in cmd]


def run_launch(step: int, mode: str, model: str, draft: dict | None, gpu: int, out_dir: Path, max_tokens: int,
               deadline: float, db, sets: list[dict], system: str, max_len: int) -> dict:
    port = 8000 + gpu
    url = f"http://127.0.0.1:{port}"
    res: dict = {"step": step, "mode": mode, "gpu": gpu, "sets": {}, "measure": "cached"}
    t0 = time.monotonic()
    cmd = with_prefix_cache(server_args(model, port, draft, max_len))
    proc = _start(cmd, gpu, out_dir / f"server-s{step}-{mode}.log")
    try:
        try:
            db._wait_ready(url, proc, min(900, deadline - time.monotonic() - 60))
        except RuntimeError:  # exited before ready: prefix caching refused beside this draft
            tail = (out_dir / f"server-s{step}-{mode}.log").read_text(errors="replace")[-1500:]
            res["prefix_cache_refused"] = tail
            res["measure"] = "sequential"
            cmd = server_args(model, port, draft, max_len)
            proc = _start(cmd, gpu, out_dir / f"server-s{step}-{mode}-nocache.log")
            db._wait_ready(url, proc, min(900, deadline - time.monotonic() - 60))
        res["cmd"], res["ready_s"] = " ".join(cmd), round(time.monotonic() - t0, 1)
        for k, spec in enumerate(sets):
            prompts = load_prompts(spec["path"], "prompt")
            per_round = spec["prompts_per_round"]
            if k == 0:  # warm-up: graphs and kernels, other seeds
                _send_all(url, requests_for(prompts, 0, per_round, max_tokens, system, seed_base=90_000), db)
            rounds = []
            for i in range(spec["rounds"]):
                if time.monotonic() > deadline - 90:
                    break
                reqs = requests_for(prompts, i, per_round, max_tokens, system)
                if res["measure"] == "cached":
                    r = round_cached(url, reqs, db)
                    if r["cache_hit_rate"] is not None and r["cache_hit_rate"] < 0.5:
                        res["cache_ineffective"] = r["cache_hit_rate"]
                        res["measure"] = "sequential"
                    rounds.append(r)
                    continue
                one_each = [reqs[j * SAMPLES] for j in range(per_round)][:SEQUENTIAL_REQUESTS]
                rounds.append(round_sequential(url, one_each, db))
            res["sets"][spec["name"]] = rounds
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        _stop(proc)
    res["wall_s"] = round(time.monotonic() - t0, 1)
    print(f"[clean] step {step} {mode}: {res['measure']}, rounds {[len(v) for v in res['sets'].values()]}, "
          f"{res.get('error', 'ok')} ({res['wall_s']}s)", flush=True)
    return res


def run(snapshots: dict[int, dict], head: str, out_dir: Path, max_tokens: int, deadline: float, sets: list[dict],
        system: str = SYSTEM, max_len: int = 33792, gpu: int = 0) -> dict:
    """Every launch in turn on one GPU, the last snapshot first (its three modes are the headline)."""
    sys.path.insert(0, f"{WORKSPACE}/scripts/benchmarks/rollout_draft")
    import decode_bench as db  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    last = max(snapshots)
    order = sorted(plan_launches(snapshots), key=lambda x: (x[0] != last, x[0] != 0, x[0]))
    results = []
    for step, mode in order:
        if time.monotonic() > deadline - 240:
            results.append({"step": step, "mode": mode, "skipped": "deadline"})
            continue
        snap = snapshots[step]
        results.append(run_launch(step, mode, snap["model"], mode_draft(mode, head, snap.get("head")), gpu, out_dir,
                                  max_tokens, deadline, db, sets, system, max_len))
    return {"order": order, "launches": results}
