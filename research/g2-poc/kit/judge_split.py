"""Score head launches from one job against base launches saved from another, with the base commit's own
judging.judge_rl_point (the rl row's four checks). Usage: python3 judge_split.py <base result.json> <base arm>
<head result.json> <head arm> <base tree>. Both jobs must share the trainer config (the workload check compares
config_sha256 and training_args)."""
import json, sys, types
base_json, base_arm, head_json, head_arm, tree = sys.argv[1:6]
sys.path[:0] = [tree, f"{tree}/scripts/benchmarks/reference"]
for name in ("tensorboard", "tensorboard.backend", "tensorboard.backend.event_processing",
             "tensorboard.backend.event_processing.event_file_loader", "tensorboard.util",
             "tensorboard.util.tensor_util"):  # only the event-file reader uses these; unused here
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["tensorboard.backend.event_processing.event_file_loader"].EventFileLoader = object
sys.modules["tensorboard.util.tensor_util"].make_ndarray = None
import judging  # noqa: E402

def launches(path, arm):
    runs = json.load(open(path))["runs"]
    out = []
    for tag in sorted(t for t in runs if t.startswith(arm + "-r")):
        m = dict(runs[tag]["rl_metrics"]); m.setdefault("result_file", f"{path}#{tag}"); out.append(m)
    return out

b, h = launches(base_json, base_arm), launches(head_json, head_arm)
if min(len(b), len(h)) < judging.MIN_REPEATS:
    # A 1+1 screen (the pinned kit refuses a speedup under MIN_REPEATS per side): the same rl_metrics checks over the
    # launches there are, and head over base samples/s. Not a kit verdict: a winner still needs 3+3.
    rl = judging.rl_metrics
    mean = lambda rs, k: [r[k] for r in rs]
    rate = lambda rs: sorted(judging._rl_rate(r, "samples") for r in rs)[len(rs) // 2]
    checks = {"workload": rl.check_workload(b, h),
              "reward": rl.check_reward(mean(b, "reward_window_mean"), mean(h, "reward_window_mean")),
              "logprob_gap": rl.check_logprob_gap(mean(b, "logprob_gap_window_mean"), mean(h, "logprob_gap_window_mean")),
              "generation_length": rl.check_generation_length(mean(b, "generation_length_window_mean"),
                                                              mean(h, "generation_length_window_mean"))}
    v = {"screen": f"{len(b)}+{len(h)} (not a kit verdict)", "base_repeats": [rate(b)], "head_repeats": [rate(h)],
         "speedup": rate(h) / rate(b), "within_noise": None, "noise_margin": None, "checks": checks}
else:
    v = judging.judge_rl_point(b, h, "samples", ("workload", "reward", "logprob_gap", "generation_length"))
print(json.dumps({k: v[k] for k in (("screen",) if "screen" in v else ()) + ("base_repeats", "head_repeats", "speedup", "within_noise", "noise_margin", "checks")},
                 indent=1, default=str))
