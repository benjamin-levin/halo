"""The replay test (standard library only): online vs frozen draft decode speed on fixed policy snapshots, without the
sampling-path noise of live RL runs. Each policy snapshot is served by vLLM (one H100 per server) three ways: no draft,
the frozen public head, and the online head snapshot pushed with that policy. Every way decodes the same fixed GSM8K
test prompts in rounds of the rollout batch (4 prompts x 4 samples = 16 sequences, temperature 1, the training
system prompt and completion cap, fixed per-sample seeds). Per round: acceptance length (the server's counters), tokens
per second, and ms per decode step (round wall / its longest completion). Bands are over rounds (prompt groups), and
the online - frozen difference is paired by round.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analyze import band, slope, t95
from e2e_common import MODEL, MODEL_REV, VLLM_ENV, WORKSPACE, draft_spec, env_with

PROMPTS = f"{WORKSPACE}/scripts/benchmarks/rollout_draft/prompts/gsm8k_test_64.jsonl"
SYSTEM = "Solve the problem step by step and put your final numeric answer in \\boxed{}."
PROMPTS_PER_ROUND, SAMPLES, WARMUP_ROUNDS = 4, 4, 2
SERVED = "policy"
MODES = ("plain", "frozen", "online")


def load_prompts(path: str = PROMPTS, field: str = "question") -> list[str]:
    return [json.loads(line)[field] for line in Path(path).read_text().splitlines() if line.strip()]


def round_requests(prompts: list[str], index: int, max_tokens: int, seed_base: int = 1000,
                   system: str = SYSTEM) -> list[dict]:
    """Round ``index``: prompts [4i, 4i+4), 4 samples each, one request per sample with its own fixed seed."""
    out = []
    for p in range(index * PROMPTS_PER_ROUND, (index + 1) * PROMPTS_PER_ROUND):
        for j in range(SAMPLES):
            out.append({"model": SERVED, "temperature": 1.0, "top_p": 1.0, "max_tokens": max_tokens, "n": 1,
                        "seed": seed_base + p * SAMPLES + j,
                        "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": prompts[p % len(prompts)]}]})
    return out


def server_args(model: str, port: int, draft: dict | None, max_len: int = 2048) -> list[str]:
    """``vllm serve`` as the training rollouts ran it (decode_bench's flags, prefix caching off), every snapshot under
    one served name, bf16 whatever the checkpoint stores."""
    args = [model, "--port", str(port), "--dtype", "bfloat16", "--served-model-name", SERVED,
            "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
            "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--no-enable-prefix-caching",
            "--gpu-memory-utilization", "0.85", "--max-model-len", str(max_len),
            "--tokenizer", MODEL, "--tokenizer-revision", MODEL_REV]
    if model == MODEL:
        args += ["--revision", MODEL_REV]
    if draft is not None:
        args += ["--speculative-config", json.dumps(draft)]
    return [VLLM_ENV, "vllm", "serve", *args]


def mode_draft(mode: str, head: str, online_head_dir: str | None) -> dict | None:
    if mode == "plain":
        return None
    if mode == "frozen":
        return draft_spec(head)
    return {"method": "eagle3", "model": online_head_dir, "num_speculative_tokens": draft_spec(head)["num_speculative_tokens"]}


def plan_launches(snapshots: dict[int, dict]) -> list[tuple[int, str]]:
    """(step, mode) per launch. At step 0 the online head is the frozen one, so it is not served twice; a snapshot
    with ``plain: False`` skips the no-draft baseline."""
    out = []
    for step in sorted(snapshots):
        for mode in MODES:
            if mode == "online" and (step == 0 or not snapshots[step].get("head")):
                continue
            if mode == "plain" and not snapshots[step].get("plain", True):
                continue
            out.append((step, mode))
    return out


def _round(url: str, requests: list[dict], db) -> dict:
    before = db.read_spec_counters(url)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        replies = list(pool.map(lambda r: db._http_json(f"{url}/v1/chat/completions", r, timeout=600), requests))
    seconds = time.perf_counter() - started
    after = db.read_spec_counters(url)
    lengths = [int(r["usage"]["completion_tokens"]) for r in replies]
    texts = [str(r["choices"][0]["message"].get("content") or "") for r in replies]
    acc = db.acceptance_from(before, after)
    lat = db.latency_from(before, after)  # the server's own decode view: prefill time is not in these
    return {"seconds": seconds, "tokens": sum(lengths), "max_len": max(lengths), "mean_len": sum(lengths) / len(lengths),
            "tok_s": sum(lengths) / seconds, "ms_per_decode_step": 1000 * seconds / max(lengths),
            "acceptance_length": acc.get("acceptance_length"), "per_position": acc.get("per_position"),
            "server_itl_ms": lat.get("server_itl_ms"), "decode_ms_per_token": lat.get("decode_ms_per_token"),
            "rep4": sum(_rep4(t) for t in texts) / len(texts),
            "clipped": sum(1 for r in replies if r["choices"][0].get("finish_reason") == "length") / len(replies)}


def _rep4(text: str) -> float:
    words = text.split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def run_launch(step: int, mode: str, model: str, draft: dict | None, gpu: int, out_dir: Path, max_tokens: int,
               deadline: float, db, sets: list[dict] | None = None, system: str = SYSTEM, max_len: int = 2048) -> dict:
    """One server for (step, mode); without ``sets`` the GSM8K test prompts, with them each set's prompts in turn
    (``{name, path, rounds}``, rows with a ``prompt`` field), rounds recorded per set."""
    port = 8000 + gpu
    url = f"http://127.0.0.1:{port}"
    log = out_dir / f"server-s{step}-{mode}.log"
    cmd = server_args(model, port, draft, max_len)
    res: dict = {"step": step, "mode": mode, "gpu": gpu, "cmd": " ".join(cmd)}
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True,
                            env=env_with(CUDA_VISIBLE_DEVICES=str(gpu), VLLM_CACHE_ROOT=f"/tmp/vllm-cache-{gpu}"))
    try:
        db._wait_ready(url, proc, min(900, deadline - time.monotonic() - 60))
        res["ready_s"] = round(time.monotonic() - t0, 1)
        if not sets:
            prompts = load_prompts()
            rounds = len(prompts) // PROMPTS_PER_ROUND
            for w in range(WARMUP_ROUNDS):  # other seeds, same shapes
                _round(url, round_requests(prompts, w, max_tokens, seed_base=90_000), db)
            res["rounds"] = [_round(url, round_requests(prompts, i, max_tokens), db) for i in range(rounds)
                             if time.monotonic() < deadline - 60]
        else:
            res["sets"] = {}
            for k, spec in enumerate(sets):
                prompts = load_prompts(spec["path"], "prompt")
                if k == 0:  # one warm-up round (other seeds) on the shortest set: graphs and kernels, not prefill
                    _round(url, round_requests(prompts, 0, max_tokens, seed_base=90_000, system=system), db)
                res["sets"][spec["name"]] = [
                    _round(url, round_requests(prompts, i, max_tokens, system=system), db)
                    for i in range(min(spec["rounds"], len(prompts) // PROMPTS_PER_ROUND))
                    if time.monotonic() < deadline - 60]
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        import os
        import signal

        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    res["wall_s"] = round(time.monotonic() - t0, 1)
    done = len(res.get("rounds", [])) or {k: len(v) for k, v in res.get("sets", {}).items()}
    print(f"[replay] step {step} {mode} gpu{gpu}: {done} rounds, {res.get('error', 'ok')}", flush=True)
    return res


def run(snapshots: dict[int, dict], head: str, out_dir: Path, max_tokens: int, deadline: float, gpus=(0, 1),
        sets: list[dict] | None = None, system: str = SYSTEM, max_len: int = 2048) -> dict:
    """Each snapshot's launches on one GPU in turn (so its modes compare on the same card); snapshots spread over
    ``gpus`` by greedy load, each GPU's queue in its own thread."""
    sys.path.insert(0, f"{WORKSPACE}/scripts/benchmarks/rollout_draft")
    import decode_bench as db  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    launches = plan_launches(snapshots)
    load = {g: 0 for g in gpus}
    queues: dict[int, list[tuple[int, str]]] = {g: [] for g in gpus}
    for step in sorted(snapshots, key=lambda s: -sum(1 for x in launches if x[0] == s)):
        mine = [x for x in launches if x[0] == step]
        g = min(load, key=load.get)
        queues[g] += mine
        load[g] += len(mine)
    results: list[dict] = []
    lock = threading.Lock()

    def worker(g: int) -> None:
        for step, mode in queues[g]:
            if time.monotonic() > deadline - 240:
                with lock:
                    results.append({"step": step, "mode": mode, "skipped": "deadline"})
                continue
            snap = snapshots[step]
            r = run_launch(step, mode, snap["model"], mode_draft(mode, head, snap.get("head")), g, out_dir,
                           max_tokens, deadline, db, sets=sets, system=system, max_len=max_len)
            with lock:
                results.append(r)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if not sets:
        return {"queues": {str(g): q for g, q in queues.items()}, "launches": results,
                "summary": summarize(results), "trends": trends(results)}
    per_set = {spec["name"]: [{"step": r["step"], "mode": r["mode"], "rounds": r.get("sets", {}).get(spec["name"], [])}
                              for r in results if "skipped" not in r] for spec in sets}
    return {"queues": {str(g): q for g, q in queues.items()}, "launches": results,
            "summary": {name: summarize(items) for name, items in per_set.items()},
            "trends": {name: trends(items) for name, items in per_set.items()}}


def _paired(a: list[dict], b: list[dict], key: str) -> dict:
    diffs = [x[key] - y[key] for x, y in zip(a, b) if x.get(key) is not None and y.get(key) is not None]
    if len(diffs) < 2:
        return {"n": len(diffs)}
    m = sum(diffs) / len(diffs)
    sd = (sum((d - m) ** 2 for d in diffs) / (len(diffs) - 1)) ** 0.5
    half = t95(len(diffs) - 1) * sd / math.sqrt(len(diffs))
    return {"n": len(diffs), "mean": m, "ci95": [m - half, m + half]}


def summarize(results: list[dict]) -> dict:
    by = {(r["step"], r["mode"]): r for r in results if r.get("rounds")}
    out: dict = {}
    for (step, mode), r in sorted(by.items()):
        rounds = r["rounds"]
        out[f"step {step} {mode}"] = {k: band([x.get(k) for x in rounds]) for k in
                                      ("acceptance_length", "tok_s", "ms_per_decode_step", "mean_len", "rep4",
                                       "clipped", "server_itl_ms", "decode_ms_per_token")}
    for step in sorted({s for s, _ in by}):
        frozen, online, plain = by.get((step, "frozen")), by.get((step, "online")), by.get((step, "plain"))
        if frozen and online:
            out[f"step {step} online - frozen"] = {k: _paired(online["rounds"], frozen["rounds"], k) for k in
                                                   ("acceptance_length", "tok_s", "ms_per_decode_step", "server_itl_ms")}
        for name, side in (("frozen", frozen), ("online", online)):
            if plain and side:
                out[f"step {step} {name} - plain"] = {k: _paired(side["rounds"], plain["rounds"], k) for k in
                                                      ("tok_s", "ms_per_decode_step")}
    return out


def trends(results: list[dict]) -> dict:
    """Least-squares trend against policy step, over every measured round: each mode's acceptance length and ms per
    decode step, and the paired online - frozen gap (from step 0, where online is the frozen head, so its gap is 0)."""
    by = {(r["step"], r["mode"]): r["rounds"] for r in results if r.get("rounds")}
    out: dict = {}
    for mode in ("frozen", "online"):
        for key in ("acceptance_length", "ms_per_decode_step", "tok_s", "server_itl_ms"):
            pts = [(s, x[key]) for (s, m), rounds in by.items() if m == mode or (mode == "online" and s == 0
                   and m == "frozen") for x in rounds if x.get(key) is not None]
            out[f"{mode} {key} per step"] = slope(pts)
    for key in ("acceptance_length", "ms_per_decode_step", "tok_s", "server_itl_ms"):
        pts = []
        for (s, m), rounds in by.items():
            if m != "frozen":
                continue
            online = by.get((s, "online"))
            if s == 0:
                pts += [(0, 0.0) for _ in rounds]
            elif online:
                pts += [(s, a[key] - b[key]) for a, b in zip(online, rounds)
                        if a.get(key) is not None and b.get(key) is not None]
        out[f"online - frozen {key} per step"] = slope(pts)
    return out


def render(summary: dict) -> str:
    lines = []
    for key, value in summary.items():
        cells = []
        for metric, b in value.items():
            if "mean" in b:
                ci = b.get("ci95")
                cells.append(f"{metric} {b['mean']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""))
        lines.append(f"{key}: " + "; ".join(cells))
    return "\n".join(lines)


if __name__ == "__main__":
    res = json.load(open(sys.argv[1]))
    rep = res.get("replay") or res
    print(render(rep["summary"]))
    for key, s in trends([r for r in rep["launches"] if r.get("rounds")]).items():
        if "slope" in s:
            print(f"trend {key}: {s['slope']:+.5f} [{s['ci95'][0]:+.5f}, {s['ci95'][1]:+.5f}] (n={s['n']})")
