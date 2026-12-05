"""CPU checks of the replay test at its container paths (Halo image python, cwd /workspace, the kit on sys.path):
the head snapshot round-trips through the strict loader, the trainer wrapper patches the push, the snapshot discovery
finds what the trainer writes, and the replay's launches, requests, server flags and summary are well formed.
Usage: python3 probe_replay.py <head> <head revision>"""

import json
import sys
import tempfile
import time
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


def longdoc_rows():
    import re

    from transformers import AutoTokenizer

    from halo.rewards.graders.citation import citation_score, paragraphs
    from longdoc_data import MODEL, MODEL_REV

    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    base = Path("/tmp/longdoc_probe")
    assert (base / "DONE").exists(), "the small build did not run"
    for name, buckets in (("train.jsonl", (4096, 8192, 16384)), ("replay_4096.jsonl", (4096,)),
                          ("replay_16384.jsonl", (16384,)), ("replay_32768.jsonl", (32768,))):
        rows = [json.loads(line) for line in (base / name).read_text().splitlines()]
        assert {r["bucket"] for r in rows} == set(buckets), (name, {r["bucket"] for r in rows})
        for r in rows:
            n = len(tok(r["prompt"], add_special_tokens=False)["input_ids"])
            assert r["bucket"] - 2000 < n <= r["bucket"] - 400, (name, r["bucket"], n)
            paras = paragraphs(r["prompt"])
            gold = paras[int(r["gold_tag"][1:])]
            answer = r["answer"].split("|||")[0]
            assert answer in gold, (answer, gold[:80])
            # A perfect completion: the sentence of the gold paragraph that holds the answer, quoted verbatim.
            sentence = next(s for s in re.split(r"(?<=[.!?]) ", gold) if answer in s)[:390]
            if len(sentence) < 8:
                sentence = gold[max(0, gold.index(answer) - 20): gold.index(answer) + len(answer) + 20]
            good = f'Some reasoning.\nAnswer: {answer}\nEvidence: [{r["gold_tag"]}] "{sentence}"'
            other = 1 if r["gold_tag"] != "P1" else 2
            assert citation_score(good, r["prompt"], r["answer"]) == 1.0, good[-200:]
            assert citation_score(good.replace(f'[{r["gold_tag"]}]', f"[P{other}]"), r["prompt"], r["answer"]) == 0.5
            assert citation_score(good + "\nwait wait wait", r["prompt"], r["answer"]) == 0.0
            assert citation_score(good.replace(sentence, sentence[::-1]), r["prompt"], r["answer"]) == 0.5
        print("INFO", name, len(rows), "rows; prompt tokens", sorted(
            len(tok(r["prompt"], add_special_tokens=False)["input_ids"]) for r in rows))


def longdoc_window():
    import os

    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    os.environ["G2_DRAFT_WINDOW"] = "6"
    import snapshot_train
    from halo.models.draft.eagle3_head import Eagle3DraftHead
    from halo.models.draft.online_term import DraftForwardTerm

    snapshot_train._install_window()
    cfg = {"hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
           "intermediate_size": 64, "rms_norm_eps": 1e-5, "rope_theta": 1e4, "draft_vocab_size": 32,
           "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 2, 3]}}
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=5,
                                         num_attention_heads=4, num_key_value_heads=2)).train()
    head = Eagle3DraftHead(cfg, 64)
    term = DraftForwardTerm(model, head, (1, 2, 3), chain_steps=3, deferred=True)
    ids = torch.randint(0, 64, (2, 20))
    model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss.backward()
    (held,) = term._queue
    assert held[0].shape == (2, 6) and held[3].shape[1] == 6, [t.shape for t in held if t is not None]
    assert held[3].storage().size() == held[3].numel(), "the crop still shares the full activations"


def longdoc_replay_plan():
    import replay
    from e2e_common import SETTINGS

    st = SETTINGS["longdoc"]
    snaps = {0: {"model": "release"}, **{s: {"model": f"c{s}", "head": f"h{s}", "plain": s in st["replay_plain_steps"]}
                                         for s in st["snapshot_steps"]}}
    launches = replay.plan_launches(snaps)
    assert len(launches) == 2 + 2 * len(st["snapshot_steps"]) + 1, launches
    prompts = replay.load_prompts("/tmp/longdoc_probe/replay_32768.jsonl", "prompt")
    reqs = replay.round_requests(prompts, 0, 192, system=st["replay_system"])
    assert reqs[0]["messages"][0]["content"].startswith("Answer the question") and len(reqs) == 16
    args = replay.server_args("release", 8000, None, st["replay_max_len"])
    assert args[args.index("--max-model-len") + 1] == "33792"
    assert all(s % st["push_every"] == 0 for s in st["snapshot_steps"])


def clean_speed_flow():
    import clean_replay
    from e2e_common import SETTINGS
    from longdoc_report import report

    st = SETTINGS["clean_speed"]
    metrics = "vllm:prefix_cache_queries_total{engine=\"0\"} 1000.0\nvllm:prefix_cache_hits_total{engine=\"0\"} 900.0\n"
    found = {k: float(v) for k, v in clean_replay._CACHE.findall(metrics)}
    assert found == {"queries": 1000.0, "hits": 900.0}, found
    cmd = clean_replay.with_prefix_cache(clean_replay.server_args("release", 8000, None, 33792))
    assert "--enable-prefix-caching" in cmd and "--no-enable-prefix-caching" not in cmd

    class FakeDB:
        def __init__(self, refuse, hit):
            self.refuse, self.hit, self.calls, self.n = refuse, hit, [], 0

        def _wait_ready(self, url, proc, timeout):
            if self.refuse:
                self.refuse = False
                raise RuntimeError("the server exited with 1 before it was ready")

        def read_spec_counters(self, url):
            self.n += 1
            return {"n": self.n}

        def acceptance_from(self, b, a):
            return {"acceptance_length": 2.5, "per_position": [0.7, 0.5, 0.3]}

        def latency_from(self, b, a):
            return {"server_itl_ms": 20.0, "decode_ms_per_token": 8.0}

        def _http_json(self, url, body, timeout):
            self.calls.append(body["max_tokens"])
            return {"usage": {"completion_tokens": body["max_tokens"]}, "choices": [{"finish_reason": "stop"}]}

    clean_replay._start = lambda cmd, gpu, log: type("P", (), {"pid": 0})()
    clean_replay._stop = lambda proc: None
    base = Path("/tmp/longdoc_probe")
    sets = [{"name": str(b), "path": str(base / f"replay_{b}.jsonl"), "rounds": 2, "prompts_per_round": k}
            for b, _, k in st["replay_sets"]]
    out = Path(tempfile.mkdtemp())
    for refuse, hit, want in ((False, 0.95, "cached"), (False, 0.1, "sequential"), (True, 0.95, "sequential")):
        db = FakeDB(refuse, hit)
        clean_replay.cache_counters = lambda url, db=db: {"queries": 100.0 * db.n, "hits": 100.0 * db.n * db.hit}
        (out / "server-s48-frozen.log").write_text("ValueError: prefix caching is not supported\n")
        r = clean_replay.run_launch(48, "frozen", "release", {"method": "eagle3"}, 0, out, 192, time.monotonic() + 600,
                                    db, sets, st["replay_system"], st["replay_max_len"])
        assert r["measure"] == want and "error" not in r, (refuse, hit, r.get("measure"), r.get("error"))
        sizes = {name: [len(x) for x in [[0]]] for name in r["sets"]}
        assert set(r["sets"]) == {"4096", "16384", "32768"} and all(len(v) == 2 for v in r["sets"].values()), sizes
        if want == "cached":
            assert db.calls.count(1) == 2 * (16 + 16 + 8), db.calls.count(1)  # every timed round was primed
    fake = {"replay": {"launches": [
        {"step": s, "mode": m, "sets": {"4096": [{"acceptance_length": 2.4 + (0.3 if m == "online" else 0),
                                                  "decode_ms_per_token": {"plain": 10, "frozen": 6, "online": 5.5}[m],
                                                  "server_itl_ms": 15, "rep4": 0.1, "mean_len": 90}] * 4}}
        for s, m in ((0, "plain"), (0, "frozen"), (48, "plain"), (48, "frozen"), (48, "online"))]}}
    rep = report(fake)["4096"]["pairs"]
    assert abs(rep["48 online speedup vs plain"]["mean"] - 10 / 5.5) < 1e-9, rep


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
    check("longdoc: built rows fit their buckets, hold the answer, and grade (with the hack cases)", longdoc_rows)
    check("longdoc: the draft window crops the held capture", longdoc_window)
    check("longdoc: replay sets, system prompt, 32K server, launch plan", longdoc_replay_plan)
    check("clean_speed: cached rounds, cache-miss and refusal fallbacks, report", clean_speed_flow)
    print(json.dumps({"done": True}))
