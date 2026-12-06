"""rollout_draft_prefetch on the online trainer, against a fake server: each step scores the round requested a step
earlier (its own on the cold first step) under the weights that sampled it, the next round is in flight while the
step trains, and a push never lands while a round is in flight."""

import collections
import contextlib
import threading
import types

import pytest
import torch
from trl import GRPOTrainer

from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from tests.common.length_deal import single_process_accelerator, tiny_llama
from tests.common.online_rounds import online_host
from tests.common.rank_rounds import ROWS_PER_RANK, VOCAB, skewed_round

GENERATIONS = 2


def _version(model, origin: float) -> int:
    return round(next(model.parameters()).detach().flatten()[0].item() - origin)


class _Server:
    """Records the version each round is sampled by; a round past the first waits for the step it should overlap."""

    def __init__(self, model, origin):
        self.model, self.origin = model, origin
        self.version, self.in_flight, self.requests = None, 0, 0
        self.pushes, self.pushed_mid_round, self.overlapped = [], [], []
        self.trained = collections.defaultdict(threading.Event)

    def sync_weights(self):
        self.pushed_mid_round.append(self.in_flight > 0)
        self.version = _version(self.model, self.origin)
        self.pushes.append(self.version)

    def generate(self, prompts, n, **_sampling):
        index, version = self.requests, self.version
        self.requests += 1
        self.in_flight += 1
        if index:  # round r is requested at step r-1 and must run while that step trains
            self.overlapped.append(self.trained[index - 1].wait(timeout=10))
        self.in_flight -= 1
        rows = [[version, *prompt] for prompt in prompts for _ in range(n)]
        return {"prompt_ids": prompts, "completion_ids": rows, "logprobs": [[[0.0]] * len(row) for row in rows]}


def _host(monkeypatch):
    host = online_host(
        tiny_llama(VOCAB, 0), slots=ROWS_PER_RANK, budget=64, accelerator=single_process_accelerator(), packed=False
    )
    host.model.train()
    host._metrics = {"train": collections.defaultdict(list)}
    host._rlrr_config, host._drop_degenerate_groups = None, False
    host._scale_rewards_std_floor, host._balance_token_mass, host._balances_rank_tokens = 0.0, False, False
    host._last_rewards_per_func, host.beta, host._online_draft = None, 0.0, None
    host._phase_timers = types.SimpleNamespace(span=lambda *_: contextlib.nullcontext())
    host.state, host._last_loaded_step, host._prefetch = types.SimpleNamespace(global_step=0), -1, True
    host._tokenize_prompts = lambda prompts: ([list(prompt) for prompt in prompts], None, {})
    origin = next(host.model.parameters()).detach().flatten()[0].item()
    server = _Server(host.model, origin)
    host.vllm_generation = types.SimpleNamespace(
        sync_weights=server.sync_weights,
        vllm_client=server,
        **dict.fromkeys(("repetition_penalty", "temperature", "top_p", "top_k", "min_p", "logprobs"), None),
        max_completion_length=8,
        structured_outputs_regex=None,
        generation_kwargs={},
    )
    batch, scored = skewed_round(0, 2), []
    batch["old_per_token_logps"] = None

    def trl_build(self, inputs):
        completions, logprobs = self._generate_single_turn([row["prompt"] for row in inputs], None, {}, GENERATIONS)
        assert len(logprobs) == len(completions)
        scored.append(
            {
                "batch": inputs[0]["batch"],
                "sampled_by": {row[0] for row in completions},
                "scored_under": _version(self.model, origin),
            }
        )
        return dict(batch)

    monkeypatch.setattr(GRPOTrainer, "_generate_and_score_completions", trl_build)
    return host, server, origin, scored


def test_each_step_scores_last_steps_round_under_its_sampling_weights_while_the_next_one_rolls_out(monkeypatch):
    host, server, origin, scored = _host(monkeypatch)
    steps = 4
    for step in range(steps):
        inputs = [{"prompt": (step, row), "batch": step} for row in range(GENERATIONS)]
        DistributedOnlineGRPOTrainer._generate_and_score_completions(host, inputs)
        # The scoring weights are swapped back: the step trains the current policy.
        assert _version(host.model, origin) == step
        with torch.no_grad():
            for param in host.model.parameters():
                param.add_(1.0)  # the optimizer step
        host.state.global_step += 1
        server.trained[step].set()  # round step+1, requested at this step, waits for its training

    # The cold step trains its own round; each later step trains the round requested a step earlier.
    assert [s["batch"] for s in scored] == [0, 0, 1, 2]
    # A round is sampled whole by one version and scored under it; the first step's round twice by version 0.
    assert [s["sampled_by"] for s in scored] == [{0}, {0}, {1}, {2}]
    assert [s["scored_under"] for s in scored] == [0, 0, 1, 2]
    assert server.pushes == [0, 1, 2, 3] and not any(server.pushed_mid_round)
    # Every prefetched round ran while the step that requested it trained: the cold round's repeat during step 0,
    # then one per step (the last still in flight at the end).
    assert server.requests == steps + 1
    host._prefetch_job[0].join(timeout=10)
    assert server.overlapped == [True] * steps
    assert len(host._metrics["train"]["prefetch/wait_s"]) == steps


def test_a_failed_request_raises_on_the_trainer_and_leaves_the_trained_weights(monkeypatch):
    host, server, origin, _ = _host(monkeypatch)

    def failing(**_):
        raise ConnectionError("server down")

    server.generate = failing
    with pytest.raises(RuntimeError, match="prefetched rollout request failed"):
        DistributedOnlineGRPOTrainer._generate_and_score_completions(host, [{"prompt": (0, 0), "batch": 0}])
    assert _version(host.model, origin) == 0


def test_eval_and_default_runs_keep_the_synchronous_round(monkeypatch):
    host, server, _, scored = _host(monkeypatch)
    synchronous = []
    monkeypatch.setattr(GRPOTrainer, "_generate_single_turn", lambda self, *a, **k: synchronous.append(1) or ([], []))
    host._prefetch = False
    DistributedOnlineGRPOTrainer._generate_single_turn(host, [[1]], None, {}, GENERATIONS)
    host._prefetch = True
    host.model.eval()
    DistributedOnlineGRPOTrainer._generate_single_turn(host, [[1]], None, {}, GENERATIONS)
    assert synchronous == [1, 1] and server.requests == 0 and host._behavior_weights is None


@pytest.mark.parametrize("processes, fused", [(2, False), (1, True)])
def test_the_trainer_refuses_prefetch_beside_more_processes_or_the_fused_ratio(processes, fused):
    host = object.__new__(DistributedOnlineGRPOTrainer)
    host._prefetch = True
    host.accelerator = types.SimpleNamespace(num_processes=processes)
    host._skips_logprob_pass = fused
    with pytest.raises(ValueError, match="rollout_draft_prefetch"):
        DistributedOnlineGRPOTrainer._refuse_unservable_prefetch(host)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
