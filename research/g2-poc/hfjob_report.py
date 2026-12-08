"""Markdown tables for a track's RESULTS file from results/<target>-*/result.json (hfjob_collect.py).
Usage: python3 hfjob_report.py <headline dir> [<ablation dir>]
Each table lists the job's arms in its setting's order, as a speedup over the first (the setting's base arm); ORDER
pins the order the track's RESULTS tables were printed in."""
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

# setting -> (arm order, base arm), where it differs from the setting's own arms.
ORDER = {"glimmer_ablation": (["plain", "dflash_sync", "async_only", "dflash_async"], "dflash_sync")}

def order(r):
    setting = r["plan"].get("setting")
    if setting in ORDER:
        return ORDER[setting]
    arms = list(r["plan"].get("arms") or r["summary"]["arms"])
    return arms, arms[0]

if __name__ == "__main__":
    for i, d in enumerate(sys.argv[1:]):
        r = load(d)
        if i:
            print()
        print(table(r, *order(r))); print(); print(checks(r))
