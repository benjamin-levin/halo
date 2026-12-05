"""CPU checks of the replay test at its container paths (Halo image python, cwd /workspace, the kit on sys.path):
the head snapshot round-trips through the strict loader, the trainer wrapper patches the push, the snapshot discovery
finds what the trainer writes, and the replay's launches, requests, server flags and summary are well formed.
Usage: python3 probe_replay.py <head> <head revision>"""

import json
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, "/opt/online_e2e")


def check(name, fn):
    try:
        fn()
        print("PASS", name, flush=True)
    except BaseException:  # noqa: BLE001
        print("FAIL", name, traceback.format_exc()[-2500:], flush=True)


def head_round_trip(head_id, rev):
    import torch
    from huggingface_hub import snapshot_download

    from halo.models.draft.eagle3_head import load_eagle3_head
    from snapshot_train import save_head

    head, _ = load_eagle3_head(head_id, rev, target_vocab=151936)
    with torch.no_grad():
        head.fc.weight.add_(0.125)
    with tempfile.TemporaryDirectory() as tmp:
        out = save_head(head, Path(snapshot_download(head_id, revision=rev)), Path(tmp) / "head-15")
        assert (out / "config.json").exists()
        again, _ = load_eagle3_head(str(out), None, target_vocab=151936)
        assert torch.equal(again.fc.weight, head.fc.weight.to(torch.bfloat16).float())
        assert torch.equal(again.d2t, head.d2t)
        print("INFO head snapshot files:", sorted(p.name for p in out.iterdir()))


def wrapper_patches_push(head_id, rev):
    import os

    os.environ.update({"G2_SNAP_STEPS": "15,30", "G2_SNAP_DIR": tempfile.mkdtemp(), "G2_HEAD": head_id,
                       "G2_HEAD_REV": rev})
    import snapshot_train
    from halo.trainers.grpo.rollout import draft_sync

    before, before_cb = draft_sync.OnlineDraft.push, draft_sync.OnlineDraft.build_callback
    snapshot_train._install()
    assert draft_sync.OnlineDraft.push is not before
    assert draft_sync.OnlineDraft.build_callback is not before_cb  # the last step's head, saved at train end
    assert Path(snapshot_train.TRAINER).exists(), snapshot_train.TRAINER


def discovery_and_launches():
    import container
    import replay
    from e2e_common import SETTINGS

    plan = {**SETTINGS["replay"], "setting": "replay", "head": "taobao"}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for step in plan["snapshot_steps"]:
            (out / "online-r1/run" / f"checkpoint-{step}").mkdir(parents=True)
            (out / "online-r1/run" / f"checkpoint-{step}/config.json").write_text("{}")
            (out / "online-r1/heads" / f"head-{step}").mkdir(parents=True)
            (out / "online-r1/heads" / f"head-{step}/model.safetensors").write_text("")
        snaps = container.replay_snapshots(plan, out, "online-r1")
    assert sorted(snaps) == [0, 15, 30], snaps
    launches = replay.plan_launches(snaps)
    print("INFO launches:", launches)
    assert launches == [(0, "plain"), (0, "frozen"), (15, "frozen"), (15, "online"), (30, "plain"), (30, "frozen"),
                        (30, "online")], launches
    prompts = replay.load_prompts()
    assert len(prompts) == 64, len(prompts)
    reqs = replay.round_requests(prompts, 3, 384)
    assert len(reqs) == 16 and len({r["seed"] for r in reqs}) == 16 and reqs[0]["max_tokens"] == 384
    args = replay.server_args(snaps[15]["model"], 8001, replay.mode_draft("online", "taobao", snaps[15]["head"]))
    assert "--revision" not in args and "--speculative-config" in args, args
    args0 = replay.server_args(snaps[0]["model"], 8000, replay.mode_draft("frozen", "taobao", None))
    assert args0[args0.index("--revision") + 1], args0
    print("INFO online server:", " ".join(args))


def summary_shape():
    import replay

    def rounds(acc, ms):
        return [{"acceptance_length": acc + 0.01 * i, "tok_s": 1000 / ms, "ms_per_decode_step": ms + 0.01 * i,
                 "mean_len": 200} for i in range(16)]

    results = [{"step": 15, "mode": "frozen", "rounds": rounds(2.3, 3.0)},
               {"step": 15, "mode": "online", "rounds": rounds(2.6, 2.8)}]
    s = replay.summarize(results)
    d = s["step 15 online - frozen"]["acceptance_length"]
    assert abs(d["mean"] - 0.3) < 1e-9, d
    print(replay.render(s))


def drift_clean_checks():
    import re

    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    import container
    from e2e_common import SETTINGS, setting_config_text

    clean = "Step 1: 3 + 4 = 7.\nStep 2: 7 * 2 = 14.\nAnswer: $\\boxed{14}$"
    loop = clean + "\n\n" + "wait " * 60
    with tempfile.TemporaryDirectory() as tmp:
        comp = Path(tmp) / "completions"
        comp.mkdir()
        for step, text in ((1, clean), (15, clean), (30, loop)):
            pq.write_table(pa.Table.from_pylist([{"step": step, "prompt": "p", "completion": text, "accuracy": 1.0,
                                                  "advantage": 0.0}] * 4), comp / f"completions_{step:05d}.parquet")
        out = container.completion_check(Path(tmp))
    reps = out["rep4_per_step"]
    assert reps[1] < 0.05 and reps[30] > 0.7 and set(out["samples"]) == {1, 15, 30}, reps
    st = SETTINGS["drift_clean"]
    cfg = yaml.safe_load(setting_config_text({"policy_lr": st["policy_lr"], "steps": st["steps"], "data": st["data"]}))
    pattern = re.compile(cfg["rewards"][1]["pattern"], re.DOTALL)
    assert pattern.search(clean) and not pattern.search(loop), cfg["rewards"]
    assert cfg["beta"] == 0.04 and cfg["mask_truncated_completions"] is True and cfg["max_completion_length"] == 160


def drift_proof_plan():
    import replay
    from e2e_common import SETTINGS

    st = SETTINGS["drift_proof"]
    snaps = {0: {"model": "release"}, **{s: {"model": f"c{s}", "head": f"h{s}", "plain": s in st["replay_plain_steps"]}
                                         for s in st["snapshot_steps"]}}
    launches = replay.plan_launches(snaps)
    assert len(launches) == 13 and st["data"]["max_completion_length"] == 192, launches
    assert all(s % st["push_every"] == 0 for s in st["snapshot_steps"]), "a snapshot on a step with no push"
    t = replay.trends([{"step": s, "mode": m, "rounds": [{"acceptance_length": 2.4 + (s / 1000 if m == "online" else
                        -s / 1000), "tok_s": 1.0, "ms_per_decode_step": 1.0}] * 4} for s, m in launches])
    assert t["online - frozen acceptance_length per step"]["slope"] > 0, t


if __name__ == "__main__":
    head_id, rev = sys.argv[1], sys.argv[2]
    check("head snapshot round-trips through the strict loader", lambda: head_round_trip(head_id, rev))
    check("snapshot_train patches OnlineDraft.push; trainer path exists", lambda: wrapper_patches_push(head_id, rev))
    check("snapshot discovery, launch plan, prompts, requests, server flags", discovery_and_launches)
    check("replay summary (paired online - frozen)", summary_shape)
    check("drift_proof: 6 snapshots, 13 launches, max tokens 192", drift_proof_plan)
    check("drift_clean: completion check reads logged parquet, rep4 flags a loop, reward pattern", drift_clean_checks)
    print(json.dumps({"done": True}))
