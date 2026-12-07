"""Markdown tables for RESULTS-glimmer.md from results/glimmer-*/result.json.
Usage: python3 glimmer_report.py <headline dir> [<ablation dir>]"""
import json, statistics as st, sys

def load(d):
    return json.load(open(f"{d}/result.json"))

def arm_rows(r):
    out = {}
    for arm, a in r["summary"]["arms"].items():
        g = lambda k: a[k]["values"]
        sps = g("samples_per_second_per_gpu")
        out[arm] = {"n": len(sps), "sps": st.mean(sps), "sd": st.stdev(sps) if len(sps) > 1 else 0.0,
                    "reward": st.mean(g("reward_window_mean")), "gap": st.mean(g("logprob_gap_window_mean")),
                    "len": st.mean(g("generation_length_window_mean")),
                    "rollout_ms_tok": st.mean(g("rollout_ms_per_generated_token")) if a.get("rollout_ms_per_generated_token") else None,
                    "acc": a.get("acceptance_mean")}
    return out

def table(r, order, base):
    rows = arm_rows(r)
    b = rows[base]["sps"]
    lines = ["| Arm | n | samples/s/GPU | vs " + base + " | reward | logprob gap | completion length |", "|---|--:|--:|--:|--:|--:|--:|"]
    for a in order:
        if a not in rows: continue
        x = rows[a]
        lines.append(f"| {a} | {x['n']} | {x['sps']:.3f} ± {x['sd']:.3f} | {x['sps'] / b:.2f}x | {x['reward']:.3f} | {x['gap']:.5f} | {x['len']:.0f} |")
    return "\n".join(lines)

def checks(r):
    out = []
    for pair, v in (r.get("kit_verdicts") or {}).items():
        if "speedup" not in v: out.append(f"{pair}: {v}"); continue
        out.append(f"**{pair}**: base {v['base_rate']:.4f}, head {v['head_rate']:.4f}, speedup {v['speedup']:.3f}, noise margin {v['noise_margin']:.3f}")
        for c, x in v["checks"].items():
            nums = {k: (round(y, 5) if isinstance(y, float) else y) for k, y in x.items() if k not in ("pass", "repeats")}
            out.append(f"- {c}: {'PASS' if x['pass'] else 'FAIL'} {nums}")
    return "\n".join(out)

if __name__ == "__main__":
    h = load(sys.argv[1])
    print(table(h, ["plain", "online_public_async"], "plain")); print(); print(checks(h))
    if len(sys.argv) > 2:
        a = load(sys.argv[2]); print(); print(table(a, ["frozen_public", "online_public_sync", "online_public_async"], "frozen_public")); print(); print(checks(a))
