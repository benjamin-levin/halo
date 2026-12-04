"""Reading of a G2 PoC result (standard library only): per arm, rates normalized by the tokens generated (arms whose
policies drift apart generate different lengths, so samples/s alone confounds speed with length), the logprob gap and
reward, and the draft's acceptance length against policy version with a least-squares slope and its 95% band.

    python3 analyze.py <result.json> [more results...]   # merged by run tag; writes <last result>.analysis.json
"""

from __future__ import annotations

import json
import math
import sys

Z95 = 1.959964


def t95(df: int) -> float:
    """Two-sided 95% Student-t quantile (Cornish-Fisher expansion; within 0.3% of the table from df 3 up)."""
    if df <= 0:
        return math.inf
    exact = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
    if df in exact:
        return exact[df]
    z = Z95
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def band(xs) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return {"n": 1, "mean": m, "values": xs}
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    half = t95(len(xs) - 1) * sd / len(xs) ** 0.5
    return {"n": len(xs), "mean": m, "sd": sd, "ci95": [m - half, m + half], "values": xs}


def slope(points: list[tuple[float, float]]) -> dict:
    """Least-squares slope of y on x with its standard error and 95% band (n - 2 degrees of freedom)."""
    n = len(points)
    if n < 3:
        return {"n": n}
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    if sxx == 0:
        return {"n": n}
    b = sum((x - mx) * (y - my) for x, y in points) / sxx
    a = my - b * mx
    rss = sum((y - a - b * x) ** 2 for x, y in points)
    se = (rss / (n - 2) / sxx) ** 0.5
    half = t95(n - 2) * se
    return {"n": n, "slope": b, "se": se, "ci95": [b - half, b + half], "intercept": a, "x_mean": mx, "y_mean": my}


def slope_difference(a: dict, b: dict) -> dict:
    """a's slope minus b's, with a Welch-style band (the smaller run's degrees of freedom)."""
    if "slope" not in a or "slope" not in b:
        return {}
    d = a["slope"] - b["slope"]
    se = (a["se"] ** 2 + b["se"] ** 2) ** 0.5
    half = t95(min(a["n"], b["n"]) - 2) * se
    return {"difference": d, "se": se, "ci95": [d - half, d + half]}


def _window(run: dict) -> tuple[int, int, list[int]]:
    """The measured window's indices into the logged steps (from measured_from_step on, over the steps a run logged,
    so a run that stopped early is read over what it finished), and the samples each step trains."""
    m = run.get("rl_metrics") or {}
    steps = run.get("steps_logged") or []
    first = m.get("measured_from_step", 3)
    per_step = m.get("samples_per_step") or run.get("samples_per_step") or 0
    return first, per_step, [i for i, s in enumerate(steps) if s >= first]


def _step_walls(run: dict) -> list:
    """rl_metrics' step walls, or the event clock's differences for a run rl_metrics refused (it stopped early)."""
    walls = (run.get("rl_metrics") or {}).get("step_wall_s")
    if walls:
        return walls
    times = run.get("step_log_times") or []
    return [None] + [b - a if None not in (a, b) else None for a, b in zip(times, times[1:])]


def arm_rates(run: dict) -> dict:
    """Rates over the kit's measured window (steps from measured_from_step on). Tokens generated per step = samples
    per step x mean completion length. ``rollout_ms_per_decode_step`` divides the rollout phase by the longest
    completion, which bounds a round's decode steps: the rate a draft changes, free of the length mix. A run that
    stopped early is read over the steps it logged and marked ``complete: false``."""
    first, per_step, idx = _window(run)
    s = run.get("series") or {}
    m = run.get("rl_metrics") or {}
    walls = _step_walls(run)
    mean_len, max_len = s.get("completions/mean_length") or [], s.get("completions/max_length") or []
    rollout = s.get("phase_time/rollout_s") or []
    out: dict = {"measured_from_step": first, "measured_steps": len(idx), "complete": bool(m)}

    def total(xs):
        vals = [xs[i] for i in idx if i < len(xs) and xs[i] is not None]
        return sum(vals) if len(vals) == len(idx) and idx else None

    tokens = total([None if x is None else x * per_step for x in mean_len]) if per_step else None
    wall, roll = total(walls), total(rollout)
    gpus = m.get("gpus") or 2
    if per_step and wall:
        out["samples_per_second_per_gpu"] = m.get("samples_per_second_per_gpu") or per_step * len(idx) / wall / gpus
    if tokens and wall:
        out["generated_tokens"] = tokens
        out["trained_tokens_per_s_per_gpu"] = tokens / wall / gpus
        out["step_ms_per_generated_token"] = 1000 * wall / tokens
    if tokens and roll:
        out["rollout_tokens_per_s"] = tokens / roll
        out["rollout_ms_per_generated_token"] = 1000 * roll / tokens
    longest = total(max_len)
    if longest and roll:
        out["rollout_ms_per_decode_step"] = 1000 * roll / longest
    for key in ("phase_time/loss_forward_s", "phase_time/sync_s", "phase_time/rollout_s"):
        v = total(s.get(key) or [])
        if v is not None:
            out[key.split("/")[1].removesuffix("_s") + "_per_step"] = v / len(idx)
    for key in ("reward", "sampling/sampling_logp_difference/mean", "completions/clipped_ratio"):
        v = total(s.get(key) or [])
        if v is not None:
            out[key.split("/")[-1] + "_window_mean"] = v / len(idx)
    return out


def acceptance_points(run: dict) -> list[tuple[float, float]]:
    return [(w["policy_version"], w["acceptance_length"]) for w in run.get("acceptance", []) if w.get("drafts", 1)]


def analyze(result: dict) -> dict:
    runs = {t: r for t, r in (result.get("runs") or {}).items() if "skipped" not in r}
    by_arm: dict[str, list[tuple[str, dict]]] = {}
    for tag, r in runs.items():
        by_arm.setdefault(tag.rsplit("-r", 1)[0], []).append((tag, r))
    out: dict = {"arms": {}}
    metric_keys = ("trained_tokens_per_s_per_gpu", "step_ms_per_generated_token", "rollout_tokens_per_s",
                   "rollout_ms_per_generated_token", "rollout_ms_per_decode_step", "loss_forward_per_step",
                   "sync_per_step", "rollout_per_step")
    for arm, rs in by_arm.items():
        rates = [arm_rates(r) for _, r in rs]
        points = [p for _, r in rs for p in acceptance_points(r)]
        km = [(r.get("rl_metrics") or {}) for _, r in rs]
        out["arms"][arm] = {
            "runs": [t for t, _ in rs],
            "complete": [x["complete"] for x in rates],
            "measured_steps": [x["measured_steps"] for x in rates],
            "samples_per_second_per_gpu": band([x.get("samples_per_second_per_gpu") for x in rates]),
            "generation_length_window_mean": band([m.get("generation_length_window_mean") for m in km]),
            "reward_window_mean": band([m.get("reward_window_mean", x.get("reward_window_mean"))
                                        for m, x in zip(km, rates)]),
            "logprob_gap_window_mean": band([m.get("logprob_gap_window_mean", x.get("mean_window_mean"))
                                             for m, x in zip(km, rates)]),
            "clipped_ratio_window_mean": band([x.get("clipped_ratio_window_mean") for x in rates]),
            **{k: band([x.get(k) for x in rates]) for k in metric_keys},
            "acceptance_slope_per_version": slope(points),
            "acceptance_slope_per_run": {t: slope(acceptance_points(r)).get("slope") for t, r in rs},
        }
    arms = out["arms"]
    base = arms.get("plain", {})
    for arm in [a for a in arms if a != "plain"]:
        for key, better in (("trained_tokens_per_s_per_gpu", "higher"), ("samples_per_second_per_gpu", "higher"),
                            ("rollout_ms_per_decode_step", "lower"), ("step_ms_per_generated_token", "lower")):
            b, h = base.get(key, {}).get("mean"), arms[arm].get(key, {}).get("mean")
            if b and h:
                out[f"{arm} vs plain: {key}"] = h / b if better == "higher" else b / h
    if "online" in arms and "frozen" in arms:
        out["online - frozen acceptance slope"] = slope_difference(
            arms["online"]["acceptance_slope_per_version"], arms["frozen"]["acceptance_slope_per_version"])
    return out


def _fmt(b) -> str:
    if not isinstance(b, dict) or "mean" not in b:
        return "-"
    if "ci95" in b:
        return f"{b['mean']:.4g} [{b['ci95'][0]:.4g}, {b['ci95'][1]:.4g}]"
    return f"{b['mean']:.4g}"


def render(a: dict) -> str:
    lines = []
    rows = ("samples_per_second_per_gpu", "trained_tokens_per_s_per_gpu", "step_ms_per_generated_token",
            "rollout_ms_per_decode_step", "rollout_ms_per_generated_token", "generation_length_window_mean",
            "clipped_ratio_window_mean",
            "loss_forward_per_step", "sync_per_step", "logprob_gap_window_mean", "reward_window_mean")
    for arm, v in a["arms"].items():
        partial = [t for t, c in zip(v["runs"], v.get("complete", [])) if not c]
        lines.append(f"== {arm} ({', '.join(v['runs'])})" + (f"  PARTIAL (stopped early): {', '.join(partial)}" if partial else ""))
        for k in rows:
            lines.append(f"  {k:32s} {_fmt(v.get(k))}")
        s = v["acceptance_slope_per_version"]
        if "slope" in s:
            lines.append(f"  acceptance slope / version         {s['slope']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]"
                         f"  (mean {s['y_mean']:.3f}, n={s['n']})")
    for k, v in a.items():
        if k != "arms":
            lines.append(f"{k}: {json.dumps(v) if isinstance(v, dict) else f'{v:.4f}'}")
    return "\n".join(lines)


def merge(paths: list[str]) -> dict:
    """Runs of several result files under one roof, a tag seen twice keeping the later file's run."""
    runs: dict = {}
    for path in paths:
        res = json.load(open(path))
        if "runs" not in res and "arms" in res:  # the 2026-12-02 online_e2e layout: one run per arm
            res = {"runs": {f"{k}-r1": v for k, v in res["arms"].items()}}
        runs.update(res["runs"])
    return {"runs": runs}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    a = analyze(merge(sys.argv[1:]))
    print(render(a))
    with open(sys.argv[-1].removesuffix(".json") + ".analysis.json", "w") as f:
        json.dump(a, f, indent=1)
