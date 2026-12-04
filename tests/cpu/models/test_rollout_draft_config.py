#!/usr/bin/env python
"""The rollout draft a GRPO run names: the config refuses a draft it cannot describe, each engine gets the launch
arguments that serve it, a family that cannot run it is refused, and the verify-cost model keeps its calibration."""

from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import pytest

from halo.configs.grpo import RolloutDraftArguments
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.configs.parser import ROLLOUT_DRAFT_ENV, HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.models.draft.engine_config import (
    SGLANG_METHOD_NAMES,
    VLLM_METHOD_NAMES,
    DraftMethod,
    DraftRequest,
    build_sglang_speculative_args,
    build_vllm_speculative_config,
    normalize_served_method,
    reject_unservable_draft,
)
from halo.models.draft.verify_cost import (
    GPU_ROOFLINES,
    OFFLINE_ENGINE,
    DraftAcceptance,
    build_model_cost,
    draft_ms,
    drained_round_speedup,
    plain_tokens_per_s,
    resolve_draft_shape,
    resolve_per_batch_tokens,
    round_speedup,
    verify_ms,
)

# gpt-oss-20b's text config fields the cost model reads, as its release declares them.
GPT_OSS_20B = SimpleNamespace(
    model_type="gpt_oss",
    hidden_size=2880,
    num_hidden_layers=24,
    num_attention_heads=64,
    num_key_value_heads=8,
    head_dim=64,
    num_local_experts=32,
    num_experts_per_tok=4,
    intermediate_size=2880,
    vocab_size=201088,
)
DENSE_4B = SimpleNamespace(
    model_type="qwen3",
    hidden_size=2560,
    num_hidden_layers=36,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    intermediate_size=9728,
    vocab_size=151936,
)


def test_no_draft_refuses_a_draft_knob():
    with pytest.raises(ValueError, match="rollout_draft_method unset"):
        RolloutDraftArguments(rollout_draft_tokens=5)


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"rollout_draft_method": "eagle3"}, "set rollout_draft_model"),
        ({"rollout_draft_method": "ngram", "rollout_draft_model": "x"}, "takes no rollout_draft_model"),
        ({"rollout_draft_tokens": True}, "rollout_draft_tokens"),
        ({"rollout_draft_method": "mtp", "rollout_draft_tokens": 0}, "rollout_draft_tokens"),
        ({"rollout_draft_method": "mtp", "rollout_draft_tree_tokens": 3}, "above rollout_draft_tokens"),
        ({"rollout_draft_method": "mtp", "rollout_draft_shape": "auto"}, "name the GPU"),
        ({"rollout_draft_method": "mtp", "rollout_draft_gpu": "A100"}, "has no roofline"),
        ({"rollout_draft_method": "mtp", "rollout_draft_online": True}, "EAGLE-3 head"),
        ({"rollout_draft_method": "mtp", "rollout_draft_first_acceptance": 1.5}, "rollout_draft_first_acceptance"),
        ({"rollout_draft_method": "dflash", "rollout_draft_model": "x", "rollout_draft_tokens": 16}, "at most 15"),
        ({"rollout_draft_method": "dflash", "rollout_draft_model": "x", "rollout_draft_topk": 2}, "at most 15"),
    ],
)
def test_the_config_refuses_a_draft_it_cannot_describe(fields, match):
    with pytest.raises(ValueError, match=match):
        RolloutDraftArguments(**fields)


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"rollout_min_p": 0.1}, "min_p"),
        ({"routing_replay": "rollout"}, "R3 needs the prefix cache"),
        ({"rollout_draft_online": True, "rollout_backend": "sglang"}, "SGLang takes no draft update"),
    ],
)
def test_the_environmental_config_refuses_what_a_draft_cannot_serve_beside(fields, match):
    with pytest.raises(ValueError, match=match):
        AsyncRolloutConfig(
            rollout_draft_method="eagle3", rollout_draft_model="org/head", rollout_server_url="http://x:1", **fields
        )


def test_vllm_takes_the_draft_as_one_speculative_config():
    request = DraftRequest("eagle3", model="org/head", revision="abc", num_tokens=3)
    assert build_vllm_speculative_config(request) == {
        "method": "eagle3",
        "num_speculative_tokens": 3,
        "model": "org/head",
        "revision": "abc",
    }
    schedule = DraftRequest("mtp", num_tokens=6, per_batch_tokens=((1, 3, 0), (4, 64, 5)))
    config = build_vllm_speculative_config(schedule)
    assert config["num_speculative_tokens"] == 5  # the deepest the schedule reaches, under the cap
    assert config["num_speculative_tokens_per_batch_size"] == [[1, 3, 0], [4, 64, 5]]
    with pytest.raises(ValueError, match="drafts a chain"):
        build_vllm_speculative_config(DraftRequest("eagle3", model="org/head", topk=4))


def test_sglang_drafts_an_mtp_tail_from_the_served_model():
    args = build_sglang_speculative_args(DraftRequest("mtp", num_tokens=1), "org/policy")
    assert args == [
        "--speculative-algorithm",
        "EAGLE",
        "--speculative-draft-model-path",
        "org/policy",
        "--speculative-num-steps",
        "1",
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        "2",
    ]
    with pytest.raises(ValueError, match="per-batch-size"):
        build_sglang_speculative_args(DraftRequest("mtp", per_batch_tokens=((1, 8, 2),)), "org/policy")


def test_every_method_has_each_engines_spelling_and_reads_back():
    for names in (VLLM_METHOD_NAMES, SGLANG_METHOD_NAMES):
        assert set(names) == set(get_args(DraftMethod))
        for method, spelled in names.items():
            # SGLang's EAGLE is an MTP tail unless its draft path says otherwise, which its client reads.
            assert normalize_served_method(spelled, names) == ("mtp" if spelled == "EAGLE" else method)
    assert normalize_served_method("qwen3_5_mtp", VLLM_METHOD_NAMES) == "mtp"
    assert normalize_served_method(None, VLLM_METHOD_NAMES) is None


def test_a_family_that_cannot_run_the_draft_is_refused():
    with pytest.raises(ValueError, match="declares none"):
        reject_unservable_draft(DraftRequest("mtp"), GPT_OSS_20B)
    reject_unservable_draft(DraftRequest("mtp"), SimpleNamespace(**vars(DENSE_4B), mtp_num_hidden_layers=1))
    # A separate MTP checkpoint (Gemma 4's assistant drafts) brings its own layers.
    reject_unservable_draft(DraftRequest("mtp", model="org/assistant"), GPT_OSS_20B)
    hybrid = SimpleNamespace(**vars(DENSE_4B), layer_types=["linear_attention", "full_attention"])
    with pytest.raises(ValueError, match="linear-attention"):
        reject_unservable_draft(DraftRequest("ngram"), hybrid)


def test_the_cost_model_keeps_its_h100_calibration():
    """Both measured H100 profiles at 8 sequences with the public EAGLE-3 head. Offline LLM API: 912 tok/s plain, 1137
    at k=3. Halo's vLLM server per step, unprofiled: 7.6 ms plain and 10.8 ms at k=3 (the profiled 10.2 ms verify and
    0.47 ms draft steps scaled by 7.6/8.1). A change to the physics that moves either fails here."""
    gpu, cost = GPU_ROOFLINES["H100"], build_model_cost(GPT_OSS_20B)
    plain = plain_tokens_per_s(gpu, cost, 8, OFFLINE_ENGINE)
    assert plain == pytest.approx(912, rel=0.03)
    offline_k3 = round_speedup(gpu, cost, 8, DraftAcceptance(0.52, 0.58), 3, OFFLINE_ENGINE)
    assert plain * offline_k3 == pytest.approx(1137, rel=0.05)
    assert verify_ms(gpu, cost, 8, 8) == pytest.approx(7.6, abs=0.05)
    assert verify_ms(gpu, cost, 8, 32) == pytest.approx(10.2 * 7.6 / 8.1, abs=0.05)
    assert verify_ms(gpu, cost, 8, 32) + draft_ms(gpu, cost, 3) == pytest.approx(10.8, abs=0.1)


def test_the_schedule_follows_the_draining_batch():
    """An on-policy round drains as sequences finish, so the batch the server sees falls toward 1. The schedule drafts
    shallower there, where verifying extra rows loads experts the step would not otherwise touch, and the drained round
    it gives beats a fixed k=3 over the same completion lengths."""
    gpu, cost = GPU_ROOFLINES["H100"], build_model_cost(GPT_OSS_20B)
    lengths = [191, 415, 544, 580, 647, 673, 926, 1014]
    for acceptance in (DraftAcceptance(0.494, 0.57), DraftAcceptance(0.59, 0.65)):
        schedule = resolve_per_batch_tokens(gpu, cost, acceptance, max_batch=16, max_depth=6)
        depth = {batch: next(k for first, last, k in schedule if first <= batch <= last) for batch in (1, 8)}
        assert 1 <= depth[1] < depth[8], schedule
        fixed = drained_round_speedup(gpu, cost, acceptance, ((1, 16, 3),), lengths)
        assert drained_round_speedup(gpu, cost, acceptance, schedule, lengths) > fixed > 1.0


def test_moe_verification_costs_drafts_at_small_batch_and_dense_does_not():
    gpu, acceptance = GPU_ROOFLINES["H100"], DraftAcceptance(0.59, 0.65)
    # Pure weight-streaming physics: the offline engine's small fixed costs hide nothing.
    moe = resolve_draft_shape(gpu, build_model_cost(GPT_OSS_20B), 1, acceptance, max_depth=8, profile=OFFLINE_ENGINE)
    dense = resolve_draft_shape(gpu, build_model_cost(DENSE_4B), 1, acceptance, max_depth=8, profile=OFFLINE_ENGINE)
    assert moe.depth == 0 and dense.depth >= 2


def test_the_schedule_covers_every_batch_size_once():
    schedule = resolve_per_batch_tokens(
        GPU_ROOFLINES["H100"], build_model_cost(GPT_OSS_20B), DraftAcceptance(0.59, 0.65), max_batch=64, max_depth=6
    )
    assert schedule[0][0] == 1 and schedule[-1][1] == 64
    assert all(prev[1] + 1 == nxt[0] for prev, nxt in zip(schedule, schedule[1:], strict=False))
    assert all(0 <= depth <= 6 for _, _, depth in schedule)
    assert all(prev[2] != nxt[2] for prev, nxt in zip(schedule, schedule[1:], strict=False))


def test_auto_shape_resolves_the_schedule_into_the_request():
    args = RolloutDraftArguments(
        rollout_draft_method="eagle3",
        rollout_draft_model="org/head",
        rollout_draft_shape="auto",
        rollout_draft_gpu="H100",
        rollout_draft_tokens=6,
        rollout_draft_max_batch=32,
    )
    request = args.build_draft_request(GPT_OSS_20B)
    assert request.per_batch_tokens[-1][1] == 32
    assert request.most_tokens <= 6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


ENTRY_DRAFT = str(
    Path(__file__).resolve().parents[3] / "scripts/benchmarks/rollout_draft/configs/qwen3-4b-online-draft.yaml"
)


def _parse_with_env_draft(monkeypatch, tmp_path, config: str, draft: str | None, *dataclass_types):
    """Parse ``config`` with HALO_ROLLOUT_DRAFT naming ``draft`` (unset for None)."""
    if draft is None:
        monkeypatch.delenv(ROLLOUT_DRAFT_ENV, raising=False)
    else:
        monkeypatch.setenv(ROLLOUT_DRAFT_ENV, draft)
    path = tmp_path / "config.yaml"
    path.write_text(config)
    parser = HaloArgumentParser(dataclass_types or (RolloutDraftArguments,))
    return parser.parse_dict(parser.load_values([str(path)]))[0]


def test_the_env_draft_switches_the_entry_draft_on_and_unset_leaves_none(monkeypatch, tmp_path):
    parsed = _parse_with_env_draft(monkeypatch, tmp_path, "{}\n", ENTRY_DRAFT)
    assert parsed.rollout_draft_method == "eagle3" and parsed.rollout_draft_online and parsed.rollout_draft_overlap
    assert _parse_with_env_draft(monkeypatch, tmp_path, "{}\n", None).rollout_draft_method is None


@pytest.mark.parametrize(
    "config, draft, match",
    [
        ("rollout_draft_tokens: 2\n", "rollout_draft_method: ngram\nrollout_draft_tokens: 3\n", "leaves unset"),
        ("{}\n", "rollout_draft_method: ngram\nlearning_rate: 1.0\n", "leaves unset"),
    ],
)
def test_the_env_draft_takes_only_draft_keys_the_config_leaves_unset(monkeypatch, tmp_path, config, draft, match):
    draft_path = tmp_path / "draft.yaml"
    draft_path.write_text(draft)
    with pytest.raises(ValueError, match=match):
        _parse_with_env_draft(monkeypatch, tmp_path, config, str(draft_path))


def test_the_env_draft_is_refused_where_no_draft_is_served(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="serves none"):
        _parse_with_env_draft(monkeypatch, tmp_path, "{}\n", ENTRY_DRAFT, ModelArguments)
