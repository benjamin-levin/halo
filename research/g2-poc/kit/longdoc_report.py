"""Per-bucket reading of a longdoc replay with the right decode metric. vLLM's inter-token latency histogram is
observed once per engine step per request (vllm/v1/metrics/stats.py: one ITL sample per iteration, however many
tokens the step emitted), so under speculative decoding ``server_itl_ms`` is time per verify step, not per token. The
per-token figure is the request decode time (last token - first token, own prefill excluded) over generated tokens:
``decode_ms_per_token``. It still includes other requests' prefill chunks that run during a request's decode.

    python3 longdoc_report.py <g2_poc_longdoc_result.json>
"""

from __future__ import annotations

import json
import sys

from analyze import band, slope, t95


def _paired(a, b, f):
    xs = [f(x, y) for x, y in zip(a, b) if None not in (x.get("decode_ms_per_token"), y.get("decode_ms_per_token"))]
    if len(xs) < 2:
        return {"n": len(xs)}
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    h = t95(len(xs) - 1) * sd / len(xs) ** 0.5
    return {"n": len(xs), "mean": m, "ci95": [m - h, m + h]}


def report(res: dict) -> dict:
    launches = [x for x in res["replay"]["launches"] if x.get("sets")]
    out: dict = {}
    for bucket in sorted({b for x in launches for b in x["sets"]}, key=int):
        by = {(x["step"], x["mode"]): x["sets"][bucket] for x in launches if x["sets"].get(bucket)}
        rows = {}
        for (step, mode), rounds in sorted(by.items()):
            rows[f"{step} {mode}"] = {k: band([r.get(k) for r in rounds]) for k in
                                      ("acceptance_length", "decode_ms_per_token", "server_itl_ms", "rep4", "mean_len")}
        pairs = {}
        for step in sorted({s for s, _ in by}):
            plain, frozen, online = by.get((step, "plain")), by.get((step, "frozen")), by.get((step, "online"))
            ratio = lambda a, b: b["decode_ms_per_token"] / a["decode_ms_per_token"]  # noqa: E731 (speedup of a)
            if plain and frozen:
                pairs[f"{step} frozen speedup vs plain"] = _paired(frozen, plain, ratio)
            if plain and online:
                pairs[f"{step} online speedup vs plain"] = _paired(online, plain, ratio)
            if frozen and online:
                pairs[f"{step} online speedup vs frozen"] = _paired(online, frozen, ratio)
                pairs[f"{step} online - frozen acceptance"] = _paired(
                    online, frozen, lambda a, b: a["acceptance_length"] - b["acceptance_length"])
        trend = {}
        for key in ("acceptance_length", "decode_ms_per_token"):
            for mode in ("frozen", "online"):
                pts = [(s, r[key]) for (s, m), rs in by.items() if m == mode or (mode == "online" and s == 0 and
                       m == "frozen") for r in rs if r.get(key) is not None]
                trend[f"{mode} {key}"] = slope(pts)
            gap = []
            for (s, m), rs in by.items():
                if m == "frozen":
                    on = by.get((s, "online"))
                    gap += [(0, 0.0)] * len(rs) if s == 0 else [(s, a[key] - b[key]) for a, b in zip(on or [], rs)]
            trend[f"online - frozen {key}"] = slope(gap)
        out[bucket] = {"rows": rows, "pairs": pairs, "trends": trend}
    return out


def _f(b, nd=3):
    if not isinstance(b, dict) or "mean" not in b:
        return "-"
    ci = b.get("ci95")
    return f"{b['mean']:.{nd}f}" + (f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]" if ci else "")


if __name__ == "__main__":
    rep = report(json.load(open(sys.argv[1])))
    for bucket, r in rep.items():
        print(f"===== {bucket} tokens")
        for k, v in r["rows"].items():
            print(f"  {k:10s} accept {_f(v['acceptance_length'], 2):22s} ms/token {_f(v['decode_ms_per_token'], 1):22s} "
                  f"ms/step {_f(v['server_itl_ms'], 1):22s} rep4 {_f(v['rep4'], 3)}")
        for k, v in r["pairs"].items():
            print(f"  {k:32s} {_f(v)}")
        for k, v in r["trends"].items():
            if "slope" in v:
                print(f"  trend {k:34s} {v['slope']:+.5f} [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}] per step")
    json.dump(rep, open(sys.argv[1].removesuffix(".json") + ".report.json", "w"), indent=1)
