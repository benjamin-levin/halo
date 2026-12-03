#!/usr/bin/env python
"""The rollout-draft decode benchmark reads acceptance off vLLM's counters over one repeat's window only, keeps both
sides' rounds on the same prompts and seeds, and reports every repeat with the ratio."""

import json

import pytest

from tests.common.repo import load_script_module

bench = load_script_module("scripts/benchmarks/rollout_draft/decode_bench.py", "rollout_draft_decode_bench")

METRICS = """# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
vllm:spec_decode_num_drafts_total{engine="0",model_name="m"} 10.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 30.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 12.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="0"} 6.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="1"} 4.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="2"} 2.0
vllm:generation_tokens_total{engine="0",model_name="m"} 99.0
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:inter_token_latency_seconds_sum{engine="0",model_name="m"} 0.5
vllm:inter_token_latency_seconds_count{engine="0",model_name="m"} 50.0
vllm:inter_token_latency_seconds_bucket{engine="0",le="0.01",model_name="m"} 40.0
"""


def test_acceptance_is_read_over_the_window():
    before = {"vllm:spec_decode_num_drafts_total": 2.0, "vllm:spec_decode_num_accepted_tokens_total": 2.0}
    after = {
        "vllm:spec_decode_num_drafts_total": 10.0,
        "vllm:spec_decode_num_draft_tokens_total": 30.0,
        "vllm:spec_decode_num_accepted_tokens_total": 12.0,
        "vllm:spec_decode_num_accepted_tokens_per_pos_total/0": 6.0,
        "vllm:spec_decode_num_accepted_tokens_per_pos_total/1": 4.0,
    }
    window = bench.acceptance_from(before, after)
    assert window["acceptance_length"] == pytest.approx(1 + 10 / 8)
    assert window["per_position"] == pytest.approx([6 / 8, 4 / 8])
    assert bench.acceptance_from({}, {}) == {}


def test_counters_parse_from_the_exposition_text(monkeypatch):
    class Reply:
        def __init__(self, text):
            self._text = text

        def read(self):
            return self._text.encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(bench.urllib.request, "urlopen", lambda url, timeout: Reply(METRICS))
    counters = bench.read_spec_counters("http://x")
    assert counters["vllm:spec_decode_num_drafts_total"] == 10.0
    assert counters["vllm:spec_decode_num_accepted_tokens_per_pos_total/2"] == 2.0
    assert "vllm:num_requests_running" not in counters
    assert counters["vllm:inter_token_latency_seconds_count"] == 50.0
    assert not any("bucket" in key for key in counters)


def test_the_steady_state_is_read_from_the_servers_latency_counters():
    before = {"vllm:request_decode_time_seconds_sum": 1.0, "vllm:request_decode_time_seconds_count": 2.0}
    after = {
        "vllm:inter_token_latency_seconds_sum": 0.5,
        "vllm:inter_token_latency_seconds_count": 50.0,
        "vllm:request_decode_time_seconds_sum": 2.6,
        "vllm:request_decode_time_seconds_count": 6.0,
        "vllm:generation_tokens_total": 204.0,
        "vllm:request_success_total": 4.0,
    }
    window = bench.latency_from(before, after)
    assert window["server_itl_ms"] == pytest.approx(10.0)
    # 1.6 s of decode over the 200 tokens generated after each request's first.
    assert window["decode_ms_per_token"] == pytest.approx(8.0)
    assert bench.latency_from({}, {}) == {"server_itl_ms": None, "decode_ms_per_token": None}


def test_rounds_use_the_same_prompts_and_seeds_on_every_side():
    config = json.loads(
        (bench.REPO_ROOT / "scripts/benchmarks/rollout_draft/configs/gpt-oss-20b-gsm8k-eagle3.json").read_text()
    )
    prompts = bench.load_prompts(config)
    first = bench._round_requests(config, prompts, 1, offset=0)
    assert len(first) * config["generations_per_prompt"] == config["concurrency"]
    assert [r["seed"] for r in first] == [config["seed"] + 2, config["seed"] + 3]
    assert first == bench._round_requests(config, prompts, 1, offset=0)
    assert first[0]["messages"][0]["role"] == "system"


def test_the_summary_reports_every_repeat_and_the_acceptance():
    def run(rates, accepted=None):
        rows = [{"tok_s": r, "mean_completion_tokens": 300.0, "decode_ms_per_token": 8.0} for r in rates]
        if accepted:
            for row in rows:
                row.update(acceptance_length=2.0, per_position=[0.6, 0.3, 0.1])
        return {"repeats": rows}

    text = bench.summarize([run([900.0, 910.0, 920.0])], [run([1100.0, 1120.0, 1140.0], accepted=True)])
    assert "900.0, 910.0, 920.0" in text and "speedup 1.231x" in text
    assert "acceptance length 2.000; per position 0.600, 0.300, 0.100" in text
    assert "draft steady state: 8.00 ms per token per sequence" in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
