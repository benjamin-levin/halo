#!/usr/bin/env python
"""The rollout draft a GRPO run names: the config refuses a draft it cannot describe, each engine gets the launch
arguments that serve it, and a family that cannot run it is refused."""

from types import SimpleNamespace
from typing import get_args

import pytest

from halo.configs.grpo import RolloutDraftArguments
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.configs.grpo_online import OnlineGRPOScriptArguments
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
from halo.trainers.grpo.rollout.engine_preflight import _draft_refusals
from halo.weight_sync.clients.base import ServedDraft
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient, _served_draft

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


@pytest.mark.parametrize("ratio", [-0.1, 1.5, float("nan"), True])
def test_the_async_ratio_is_refused_outside_zero_to_one(ratio):
    with pytest.raises(ValueError, match="rollout_draft_async_ratio"):
        RolloutDraftArguments(rollout_draft_async_ratio=ratio)


def test_the_async_ratio_is_accepted_in_range_with_or_without_prefetch():
    for ratio in (0.0, 0.5, 1.0, 0):
        RolloutDraftArguments(rollout_draft_async_ratio=ratio)
        RolloutDraftArguments(rollout_draft_async_ratio=ratio, rollout_draft_prefetch=True)


@pytest.mark.parametrize("ratio", ["Auto", "", "0.5", "fast"])
def test_the_async_ratio_takes_no_string_but_auto(ratio):
    with pytest.raises(ValueError, match="rollout_draft_async_ratio"):
        RolloutDraftArguments(rollout_draft_async_ratio=ratio)


def test_the_auto_async_ratio_is_accepted_with_its_controller_knobs():
    RolloutDraftArguments(rollout_draft_async_ratio="auto")
    RolloutDraftArguments(
        rollout_draft_async_ratio="auto",
        rollout_draft_prefetch=True,
        rollout_draft_async_drift_budget=1.5,
        rollout_draft_async_ratio_init=1.0,
        rollout_draft_async_ratio_min=0.05,
        rollout_draft_async_ratio_eta=1.0,
    )


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"rollout_draft_async_drift_budget": 0.0}, "rollout_draft_async_drift_budget"),
        ({"rollout_draft_async_drift_budget": float("inf")}, "rollout_draft_async_drift_budget"),
        ({"rollout_draft_async_ratio_min": 0.0}, "rollout_draft_async_ratio_min"),
        ({"rollout_draft_async_ratio_min": 1.5}, "rollout_draft_async_ratio_min"),
        ({"rollout_draft_async_ratio_eta": 0.0}, "rollout_draft_async_ratio_eta"),
        ({"rollout_draft_async_ratio_eta": True}, "rollout_draft_async_ratio_eta"),
        ({"rollout_draft_async_ratio_init": 0.05}, "rollout_draft_async_ratio_init"),
        ({"rollout_draft_async_ratio_init": 1.1}, "rollout_draft_async_ratio_init"),
    ],
)
def test_the_auto_async_ratio_refuses_bad_controller_knobs(fields, match):
    with pytest.raises(ValueError, match=match):
        RolloutDraftArguments(rollout_draft_async_ratio="auto", **fields)


def test_a_fixed_async_ratio_refuses_the_controller_knobs():
    with pytest.raises(ValueError, match="rollout_draft_async_drift_budget"):
        RolloutDraftArguments(rollout_draft_async_ratio=0.5, rollout_draft_async_drift_budget=3.0)


def test_auto_reaches_the_config_from_yaml_and_the_command_line(tmp_path):
    parser = HaloArgumentParser(OnlineGRPOScriptArguments)
    config = tmp_path / "c.yaml"
    config.write_text("rollout_draft_async_ratio: auto\n")
    assert parser.load_values([str(config)])["rollout_draft_async_ratio"] == "auto"
    values = parser.load_values([str(config), "--rollout_draft_async_ratio=0.25"])
    assert values["rollout_draft_async_ratio"] == 0.25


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
        ({"rollout_draft_method": "mtp", "rollout_draft_online": True}, "EAGLE-3 head"),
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


# A track's draft file as HALO_ROLLOUT_DRAFT reads it: an online EAGLE-3 head trained off the critical path.
ENTRY_DRAFT_TEXT = (
    "rollout_draft_method: eagle3\nrollout_draft_model: org/head\nrollout_draft_revision: " + "0" * 40 + "\n"
    "rollout_draft_tokens: 3\nrollout_draft_online: true\nrollout_draft_learning_rate: 1.0e-5\n"
    "rollout_draft_overlap: true\nrollout_draft_push_every: 4\nrollout_draft_prefetch: true\n"
)


def _entry_draft(tmp_path) -> str:
    path = tmp_path / "entry-draft.yaml"
    path.write_text(ENTRY_DRAFT_TEXT)
    return str(path)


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
    parsed = _parse_with_env_draft(monkeypatch, tmp_path, "{}\n", _entry_draft(tmp_path))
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
        _parse_with_env_draft(monkeypatch, tmp_path, "{}\n", _entry_draft(tmp_path), ModelArguments)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_adaptive_verification_is_one_speculative_config_key_and_absent_when_off():
    base = DraftRequest("eagle3", model="org/head", num_tokens=5)
    assert "enable_adaptive_verification" not in build_vllm_speculative_config(base)
    on = build_vllm_speculative_config(base._replace(adaptive=True))
    assert on["enable_adaptive_verification"] is True and on["num_speculative_tokens"] == 5


def test_the_config_refuses_adaptive_verification_of_a_tree_and_on_sglang():
    draft = {"rollout_draft_method": "eagle3", "rollout_draft_model": "org/head", "rollout_draft_adaptive": True}
    with pytest.raises(ValueError, match="rollout_draft_topk"):
        RolloutDraftArguments(**draft, rollout_draft_topk=2)
    with pytest.raises(ValueError, match="SGLang has none"):
        AsyncRolloutConfig(**draft, rollout_server_url="http://x:1", rollout_backend="sglang")
    assert RolloutDraftArguments(**draft).build_draft_request().adaptive is True


@pytest.mark.parametrize("served_on, run_on", [(False, True), (True, False)])
def test_the_preflight_refuses_an_adaptive_mismatch_either_way(served_on, run_on):
    request = DraftRequest("eagle3", model="org/head", num_tokens=5, adaptive=run_on)
    served = ServedDraft("eagle3", num_tokens=5, model="org/head", topk=1, adaptive=served_on)
    (refusal,) = _draft_refusals(VLLMWeightSyncClient, served, request)
    assert "adaptively" in refusal
    assert not _draft_refusals(VLLMWeightSyncClient, served._replace(adaptive=run_on), request)


def test_a_served_speculative_config_reports_adaptive_verification_default_off():
    assert _served_draft({"method": "eagle3", "num_speculative_tokens": 5}).adaptive is False
    assert _served_draft({"method": "eagle3", "enable_adaptive_verification": True}).adaptive is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
