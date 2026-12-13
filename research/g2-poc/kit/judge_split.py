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
v = judging.judge_rl_point(b, h, "samples", ("workload", "reward", "logprob_gap", "generation_length"))
print(json.dumps({k: v[k] for k in ("base_repeats", "head_repeats", "speedup", "within_noise", "noise_margin", "checks")},
                 indent=1, default=str))
