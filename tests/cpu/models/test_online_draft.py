#!/usr/bin/env python
"""The online EAGLE-3 head trains from the policy's own forward without touching the policy: the policy's gradients
are bit-identical with the hooks installed, a no-grad or eval forward trains nothing, padding scores nothing, one step
moves the head, and a push opens the draft session with the checkpoint's keys and returns to the policy's."""

import copy
import json
import threading

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from halo.configs.grpo import RolloutDraftArguments
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.draft.eagle3_head import Eagle3DraftHead, load_eagle3_head
from halo.models.draft.online_term import CHAIN_STEP_DECAY, DraftForwardTerm, draft_chain_loss
from halo.trainers.grpo.rollout.draft_sync import DRAFT_CE_KEY, DRAFT_FINISH_KEY, DRAFT_TOP1_KEY, OnlineDraft

VOCAB, DRAFT_VOCAB, HIDDEN = 64, 32, 32
HEAD_CONFIG = {
    "hidden_size": HIDDEN,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "intermediate_size": 64,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "draft_vocab_size": DRAFT_VOCAB,
    "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 2, 3]},
}


def _policy() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(config).train()


@pytest.fixture
def head_dir(tmp_path):
    torch.manual_seed(1)
    head = Eagle3DraftHead(HEAD_CONFIG, VOCAB)
    state = {name: param.detach().to(torch.bfloat16).contiguous() for name, param in head.named_parameters()}
    # Draft id i is target id 2i for the first half: tokens outside it are not draftable.
    state["d2t"] = torch.arange(DRAFT_VOCAB)
    state["t2d"] = torch.zeros(VOCAB, dtype=torch.bool)
    save_file(state, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(HEAD_CONFIG))
    return tmp_path


def _rows() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(2)
    ids = torch.randint(0, VOCAB, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, :4] = 0  # a left-padded prompt
    return ids, mask


def _loss(model, ids, mask) -> torch.Tensor:
    return model(input_ids=ids, attention_mask=mask, labels=ids).loss


def test_the_head_loads_the_checkpoint_layout_and_refuses_another(head_dir):
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    assert head.tap_layers == (1, 2, 3)
    assert head.draft_targets(torch.tensor([0, 2, 3, 30])).tolist() == [0, 1, -100, 15]
    stored = load_file(str(head_dir / "model.safetensors"))
    del stored["fc.weight"]
    save_file(stored, str(head_dir / "model.safetensors"))
    with pytest.raises(ValueError, match=r"missing \['fc.weight'\]"):
        load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)


def test_partial_rotary_heads_rotate_only_their_share_at_the_releases_theta():
    """yuyijiong/Qwen3.5-4B-Eagle3's attention: theta 1e7 under rope_parameters, a quarter of each 160-wide head rotated.
    The unrotated channels must pass through untouched, and the rotated ones must turn at that theta."""
    config = {
        **{key: value for key, value in HEAD_CONFIG.items() if key != "rope_theta"},
        "head_dim": 160,
        "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25},
    }
    attention = Eagle3DraftHead(config, VOCAB).midlayer.self_attn
    assert attention.rotary_dim == 40
    expected = 1.0 / 1e7 ** (torch.arange(0, 40, 2).float() / 40)
    assert torch.allclose(attention.inv_freq, expected)
    states = torch.randn(1, 4, 3, 160)
    positions = torch.tensor([[0, 5, 9]])
    turned = attention._rotate(states, positions)
    assert torch.equal(turned[..., 40:], states[..., 40:])
    assert torch.equal(turned[:, :, 0], states[:, :, 0])  # position 0 does not turn
    assert not torch.allclose(turned[:, :, 1, :40], states[:, :, 1, :40])


def _chain_inputs(head):
    torch.manual_seed(3)
    ids, mask = _rows()
    taps = torch.randn(*ids.shape, 3 * HIDDEN)
    embeddings = torch.randn(*ids.shape, HIDDEN)
    return taps, embeddings, ids, mask.bool()


def test_the_chain_loss_is_the_one_step_loss_at_one_step(head_dir):
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    taps, embeddings, ids, valid = _chain_inputs(head)
    loss, sums = draft_chain_loss(head, taps, embeddings, ids, valid, steps=1)
    next_embeds = torch.cat([embeddings[:, 1:], embeddings[:, -1:]], dim=1)
    positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
    logits = head(taps, next_embeds, positions, valid)[:, :-2]
    scored = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
    targets = head.draft_targets(ids[:, 2:]).masked_fill(~scored, LABEL_IGNORE_INDEX)
    expected = torch.nn.functional.cross_entropy(
        logits.reshape(-1, DRAFT_VOCAB), targets.reshape(-1), ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
    )
    assert torch.allclose(loss, expected, rtol=1e-5)
    assert sums.positions.item() == (targets != LABEL_IGNORE_INDEX).sum().item()


def test_each_chain_step_adds_its_decayed_term_and_reads_the_previous_steps_residual(head_dir):
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    taps, embeddings, ids, valid = _chain_inputs(head)
    one, _ = draft_chain_loss(head, taps, embeddings, ids, valid, steps=1)
    two, _ = draft_chain_loss(head, taps, embeddings, ids, valid, steps=2)
    assert two > one
    # Step 1 trains fc and the layer through step 0's residual: zeroing taps' later rows moves step 1's term.
    second = (two - one) / CHAIN_STEP_DECAY
    other_taps = taps.clone()
    other_taps[:, :, :] *= 2
    moved_two, _ = draft_chain_loss(head, other_taps, embeddings, ids, valid, steps=2)
    moved_one, _ = draft_chain_loss(head, other_taps, embeddings, ids, valid, steps=1)
    assert not torch.allclose(second, (moved_two - moved_one) / CHAIN_STEP_DECAY)


def test_soft_targets_replace_the_sampled_token_where_the_forward_has_logits(head_dir):
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    taps, embeddings, ids, valid = _chain_inputs(head)
    hard, _ = draft_chain_loss(head, taps, embeddings, ids, valid, steps=2)
    # Logits that put all mass on each row's sampled next token reproduce the hard loss over those rows.
    one_hot = torch.full((ids.size(0), ids.size(1), VOCAB), -1e4)
    one_hot.scatter_(-1, torch.cat([ids[:, 1:], ids[:, -1:]], 1).unsqueeze(-1), 1e4)
    # Undraftable next tokens have no draft-vocabulary target in either form; drop them from the comparison.
    draftable = head.draft_targets(ids) != LABEL_IGNORE_INDEX
    drafted_ids = ids.masked_fill(~draftable, 0)
    hard_all, _ = draft_chain_loss(head, taps, embeddings, drafted_ids, valid, steps=2)
    one_hot = torch.full((ids.size(0), ids.size(1), VOCAB), -1e4)
    one_hot.scatter_(-1, torch.cat([drafted_ids[:, 1:], drafted_ids[:, -1:]], 1).unsqueeze(-1), 1e4)
    soft, _ = draft_chain_loss(head, taps, embeddings, drafted_ids, valid, steps=2, target_logits=one_hot)
    assert torch.allclose(soft, hard_all, rtol=1e-4)
    assert not torch.allclose(hard, hard_all)


def test_the_policys_gradients_are_untouched(head_dir):
    plain, hooked = _policy(), _policy()
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    DraftForwardTerm(hooked, head, head.tap_layers, chain_steps=3)
    ids, mask = _rows()
    _loss(plain, ids, mask).backward()
    _loss(hooked, ids, mask).backward()
    for (name, a), (_, b) in zip(plain.named_parameters(), hooked.named_parameters(), strict=True):
        assert torch.equal(a.grad, b.grad), name
    assert all(param.grad is not None and param.grad.abs().sum() > 0 for param in head.parameters())


def test_only_a_grad_enabled_training_forward_trains_the_head(head_dir):
    model = _policy()
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    term = DraftForwardTerm(model, head, head.tap_layers)
    ids, mask = _rows()
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask)
    model.eval()
    model(input_ids=ids, attention_mask=mask)
    assert all(param.grad is None for param in head.parameters())
    assert term.take_sums(torch.device("cpu")).positions.item() == 0


def test_padding_and_undraftable_tokens_score_nothing(head_dir):
    model = _policy()
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    term = DraftForwardTerm(model, head, head.tap_layers)
    ids, mask = _rows()
    model.model(input_ids=ids, attention_mask=mask)  # the backbone alone: no logits, so sampled targets
    draftable = head.draft_targets(ids[:, 2:]) != -100
    # Row 0 scores its 10 targets, row 1 the 6 whose three tokens all sit past the padding.
    expected = draftable[0].sum() + draftable[1, 4:].sum()
    assert term.take_sums(torch.device("cpu")).positions.item() == expected.item()


def test_a_step_moves_the_head_and_a_push_loads_it_into_the_draft_session(head_dir):
    model = _policy()
    args = RolloutDraftArguments(
        rollout_draft_method="eagle3",
        rollout_draft_model=str(head_dir),
        rollout_draft_online=True,
    )
    draft = OnlineDraft(model, args)
    before = copy.deepcopy(draft.head.state_dict())
    ids, mask = _rows()
    _loss(model, ids, mask).backward()
    metrics = draft.step()
    assert set(metrics) >= {DRAFT_CE_KEY, DRAFT_TOP1_KEY} and metrics[DRAFT_CE_KEY] > 0
    assert not torch.equal(before["fc.weight"], draft.head.fc.weight)
    assert all(param.grad is None for param in draft.head.parameters())

    calls = []

    class Sender:
        def select_session_target(self, target):
            calls.append(("target", target))

        def scope_co_load_groups(self, names):
            list(names)

        def update_named_param(self, name, tensor, *, owned=False):
            calls.append(("param", name, tensor.dtype))

        def finish_weight_update(self):
            calls.append(("finish",))

        def abort_weight_update(self):
            calls.append(("abort",))

    draft.push(Sender(), step=1)
    names = [call[1] for call in calls if call[0] == "param"]
    assert calls[0] == ("target", True) and calls[-2:] == [("finish",), ("target", False)]
    assert set(names) == {name for name, _ in draft.head.named_parameters()}
    assert "midlayer.self_attn.q_proj.weight" in names and "d2t" not in names
    assert all(call[2] == torch.bfloat16 for call in calls if call[0] == "param")


def _draft(head_dir, **keys) -> tuple[OnlineDraft, LlamaForCausalLM]:
    args = RolloutDraftArguments(
        rollout_draft_method="eagle3", rollout_draft_model=str(head_dir), rollout_draft_online=True, **keys
    )
    model = _policy()
    return OnlineDraft(model, args), model


def test_overlap_holds_the_taps_and_applies_the_inline_update_one_launch_later(head_dir):
    (inline, inline_model), (overlap, overlap_model) = _draft(head_dir), _draft(head_dir, rollout_draft_overlap=True)
    ids, mask = _rows()
    _loss(inline_model, ids, mask).backward()
    expected = inline.step()

    _loss(overlap_model, ids, mask).backward()
    # The loss forward only held the capture: no head gradient yet, and the step end has nothing to apply.
    assert all(param.grad is None for param in overlap.head.parameters())
    assert overlap.term.queued == 1
    assert overlap.finish() == {}
    overlap.launch()
    assert overlap.term.queued == 0
    got = overlap.finish()
    assert got.pop(DRAFT_FINISH_KEY) >= 0
    assert got.keys() == expected.keys()
    for key in expected:
        assert got[key] == pytest.approx(expected[key], rel=1e-4), key
    for (name, a), (_, b) in zip(inline.head.named_parameters(), overlap.head.named_parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6), name
    # Nothing held: a second launch and finish change nothing.
    before = copy.deepcopy(overlap.head.state_dict())
    overlap.launch()
    assert overlap.finish() == {}
    assert all(torch.equal(before[k], v) for k, v in overlap.head.state_dict().items())


def test_push_every_skips_the_pushes_between(head_dir):
    draft, _ = _draft(head_dir, rollout_draft_push_every=2)
    pushed = []

    class Sender:
        def select_session_target(self, target):
            pass

        def scope_co_load_groups(self, names):
            list(names)

        def update_named_param(self, name, tensor, *, owned=False):
            pass

        def finish_weight_update(self):
            pushed.append(True)

        def abort_weight_update(self):
            pass

    for step in range(5):
        draft.push(Sender(), step=step)
    assert len(pushed) == 3  # steps 0, 2 and 4


def test_the_schedule_keys_need_an_online_head(head_dir):
    for keys in ({"rollout_draft_overlap": True}, {"rollout_draft_push_every": 3}):
        with pytest.raises(ValueError, match="rollout_draft_online: true"):
            RolloutDraftArguments(rollout_draft_method="eagle3", rollout_draft_model=str(head_dir), **keys)
    with pytest.raises(ValueError):
        _draft(head_dir, rollout_draft_push_every=0)


def test_row_chunks_give_the_whole_batchs_loss_and_gradients(head_dir):
    sums, grads = [], []
    for chunk_tokens in (10_000, 1):  # one chunk; one row per chunk
        model = _policy()
        head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
        term = DraftForwardTerm(model, head, head.tap_layers, chain_steps=3, chunk_tokens=chunk_tokens)
        ids, mask = _rows()
        _loss(model, ids, mask).backward()
        sums.append(term.take_sums(torch.device("cpu")))
        grads.append([param.grad.clone() for param in head.parameters()])
    for a, b in zip(*sums, strict=True):
        assert torch.allclose(a, b, rtol=1e-5)
    # The head runs under bf16 autocast, whose matmul rounding depends on the batch shape: equal to bf16 precision.
    for a, b in zip(*grads, strict=True):
        assert (a - b).norm() <= 1e-2 * a.norm()


def test_overlap_holds_only_the_capture_and_frees_it_and_its_gradients(head_dir):
    """Memory accounting of the overlap path: after the loss forward it holds one capture (ids, mask, embeddings, the
    three taps and the logits cut to the draft vocabulary) and nothing else; the launch releases the capture, and the
    finish frees the head's gradients, so nothing of the head's update survives into the next loss forward."""
    draft, model = _draft(head_dir, rollout_draft_overlap=True)
    ids, mask = _rows()
    _loss(model, ids, mask).backward()
    rows, length = ids.shape
    expected = (
        ids.numel() * ids.element_size()  # ids
        + ids.numel()  # the bool mask
        + rows * length * HIDDEN * 4  # embeddings, fp32 on CPU
        + rows * length * 3 * HIDDEN * 4  # taps
        + rows * length * DRAFT_VOCAB * 4  # logits over the draft vocabulary only, not the target's 64
    )
    assert draft.term.held_bytes() == expected
    draft.launch()
    assert draft.term.held_bytes() == 0 and draft.term.queued == 0
    draft._launched.join()  # the worker thread trains the head; finish() joins it the same way
    assert all(param.grad is not None for param in draft.head.parameters())
    assert DRAFT_FINISH_KEY in draft.finish()
    assert all(param.grad is None for param in draft.head.parameters())
    assert draft._launched is None


def test_the_launch_returns_before_the_head_trains_and_a_worker_failure_raises_at_finish(head_dir, monkeypatch):
    """The rollout request must not wait on the head: launch() only hands the captures to a thread. What the thread
    raises reaches the main thread at finish()."""
    draft, model = _draft(head_dir, rollout_draft_overlap=True)
    ids, mask = _rows()
    _loss(model, ids, mask).backward()
    gate = threading.Event()
    trained = draft.term.run_queued

    def blocked(queue):
        gate.wait(10)
        trained(queue)

    monkeypatch.setattr(draft.term, "run_queued", blocked)
    draft.launch()
    assert draft._launched.is_alive() and all(param.grad is None for param in draft.head.parameters())
    gate.set()
    assert draft.finish()[DRAFT_CE_KEY] > 0

    _loss(model, ids, mask).backward()
    monkeypatch.setattr(draft.term, "run_queued", lambda queue: 1 / 0)
    draft.launch()
    with pytest.raises(RuntimeError, match="worker thread"):
        draft.finish()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
