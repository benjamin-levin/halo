"""CPU checks of the launch changes: the shared server flags, the cache roots, the startup readout of a vLLM log.
    pytest research/g2-poc/kit/test_launch.py   (needs the checkout's scripts/benchmarks/rollout_draft; no GPU)"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import container  # noqa: E402
import e2e_common as ec  # noqa: E402

ROOT = str(pathlib.Path(__file__).resolve().parents[3])


def test_graph_flags_are_on_both_sides_and_only_there():
    plain = ec.server_cmd("plain", "taobao", ROOT, 4096, graphs=ec.GRAPHS)
    head = ec.server_cmd("online", "taobao", ROOT, 4096, graphs=ec.GRAPHS)
    flags = ["--cudagraph-capture-sizes", *map(str, ec.GRAPH_SIZES)]
    for cmd in (plain, head):
        i = cmd.index("--cudagraph-capture-sizes")
        assert "--max-num-seqs" not in cmd
        assert cmd[i:i + len(flags)] == flags
    assert "--speculative-config" not in plain and "--speculative-config" in head
    assert "--cudagraph-capture-sizes" not in ec.server_cmd("plain", "taobao", ROOT, 4096)


def test_every_launch_batch_has_a_graph():
    sizes = ec.GRAPH_SIZES
    cap = lambda n: min(s for s in sizes if s >= n)  # noqa: E731
    assert all(cap(n) - n < 8 for n in range(1, 17))  # plain decode: 1..16 sequences
    assert all(cap(4 * n) % 4 == 0 and cap(4 * n) - 4 * n < 8 for n in range(1, 17))  # 3 draft tokens: 4 per sequence


def test_cache_root_is_persistent_only_when_asked():
    assert container.cache_dir({}, "plain-r1") == "/tmp/vllm-cache"
    assert container.cache_dir({"persist_cache": "shared"}, "plain-r1") == "/cache/vllm-cache/v1"
    per = {"persist_cache": "per_arm", "persist_cache_key": "k"}
    assert container.cache_dir(per, "plain-r1") == container.cache_dir(per, "plain-r2") == "/cache/vllm-cache/k/plain"
    assert container.cache_dir(per, "online_custom_async-r1") != container.cache_dir(per, "plain-r1")
    assert container.cache_env("/c")["VLLM_CACHE_ROOT"] == "/c"
    import os
    os.environ["G2_CACHE_ROOT"] = "/pcache/vllm"
    try:
        assert container.cache_dir({}, "plain-r1") == "/pcache/vllm"
    finally:
        del os.environ["G2_CACHE_ROOT"]
    assert ec.SETTINGS["headline"]["persist_cache"] == "shared" and ec.SETTINGS["headline"]["server_graphs"] == ec.GRAPHS


def test_trainer_waits_long_enough_for_the_server():
    assert "--vllm_server_timeout=900" in ec.entry_cmd("/tmp/x")


def test_startup_readout():
    text = ("(EngineCore pid=1) INFO 12-07 14:40:24 [monitor.py:62] [backbone] torch.compile took 19.34 s in total\n"
            "(EngineCore pid=1) INFO 12-07 14:40:39 [model_runner.py:1127] Graph capturing finished in 9 secs, took 1.55 GiB\n"
            "(EngineCore pid=1) INFO 12-07 14:41:09 [core.py:395] init engine (profile, create kv cache, warmup model) took 71.39 s\n")
    out = container.startup_timings(text)
    assert out["torch_compile_s"] == [19.34] and out["graph_capture_s"] == [9] and out["init_engine_s"] == [71.39]
