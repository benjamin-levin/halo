#!/usr/bin/env python
"""A run that names a draft is refused by a server drafting otherwise, read off ``/server_info`` on either engine, and
a draft push opens the engine's draft session, not the policy's."""

import pytest

from halo.models.draft.engine_config import DraftRequest
from halo.trainers.grpo.rollout.engine_preflight import ServerRequirements, verify_server_flags
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from tests.common.fake_engines import FakeSGLangServer, FakeVLLMServer

EAGLE3 = DraftRequest("eagle3", model="org/head", num_tokens=3)


@pytest.fixture
def vllm():
    server = FakeVLLMServer()
    yield server
    server.close()


@pytest.fixture
def sglang():
    server = FakeSGLangServer()
    yield server
    server.close()


def _verify(server, backend: str, draft: DraftRequest | None) -> None:
    verify_server_flags(
        [server.url], ServerRequirements(is_moe=False, draft=draft), backend=backend, connection_timeout=5
    )


def test_a_vllm_server_serving_the_named_draft_passes(vllm):
    vllm.speculative_config = {"method": "eagle3", "model": "org/head", "num_speculative_tokens": 3}
    _verify(vllm, "vllm", EAGLE3)


@pytest.mark.parametrize(
    "served, match",
    [
        (None, "drafts with nothing where the run names eagle3"),
        ({"method": "eagle3", "model": "org/head", "num_speculative_tokens": 5}, "drafts 5 tokens"),
        ({"method": "eagle3", "model": "org/other", "num_speculative_tokens": 3}, "'org/other'"),
        ({"method": "qwen3_5_mtp", "num_speculative_tokens": 3}, "drafts with mtp"),
    ],
)
def test_a_vllm_server_drafting_otherwise_is_refused_with_the_launch_config(vllm, served, match):
    vllm.speculative_config = served
    with pytest.raises(ValueError, match=match) as raised:
        _verify(vllm, "vllm", EAGLE3)
    assert '{"method":"eagle3","num_speculative_tokens":3,"model":"org/head"}' in str(raised.value)


def test_a_run_naming_no_draft_checks_none(vllm):
    vllm.speculative_config = {"method": "ngram", "num_speculative_tokens": 4}
    _verify(vllm, "vllm", None)


def test_an_sglang_server_reports_its_mtp_draft_as_eagle(sglang):
    sglang.speculative = {
        "speculative_algorithm": "EAGLE",
        "speculative_num_steps": 1,
        "speculative_eagle_topk": 1,
        "speculative_draft_model_path": sglang.model_path,
    }
    _verify(sglang, "sglang", DraftRequest("mtp", num_tokens=1))
    with pytest.raises(ValueError, match="branches 1 ways per step where the run names 2"):
        _verify(sglang, "sglang", DraftRequest("mtp", num_tokens=1, topk=2))


def test_an_sglang_eagle_head_is_told_from_an_mtp_tail_by_its_draft_path(sglang):
    sglang.speculative = {
        "speculative_algorithm": "EAGLE",
        "speculative_num_steps": 3,
        "speculative_eagle_topk": 1,
        "speculative_draft_model_path": "org/eagle-head",
    }
    _verify(sglang, "sglang", DraftRequest("eagle", model="org/eagle-head", num_tokens=3))
    with pytest.raises(ValueError, match="drafts with eagle where the run names mtp"):
        _verify(sglang, "sglang", DraftRequest("mtp", num_tokens=3))


def test_a_draft_push_opens_the_draft_session_and_returns_to_the_policy(vllm):
    client = VLLMWeightSyncClient(base_url=vllm.url)
    client.select_session_target(True)
    client.open_update_session()
    client.select_session_target(False)
    client.open_update_session()
    assert vllm.session_opens == ["/start_draft_weight_update", "/start_weight_update"]


def test_sglang_refuses_a_draft_session_before_pausing(sglang):
    client = SGLangWeightSyncClient(base_url=sglang.url)
    with pytest.raises(ValueError, match="takes no update of its speculative draft model"):
        client.select_session_target(True)
    assert not sglang.paused


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
