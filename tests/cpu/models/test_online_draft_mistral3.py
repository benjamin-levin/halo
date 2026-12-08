#!/usr/bin/env python
"""The online EAGLE-3 head on a multimodal composite (Mistral3: Pixtral + a ministral3 text tower, which the composite
calls with inputs_embeds alone): the capture arms on the composite, trains the head, leaves the policy's gradients
alone, also under LoRA; and a YaRN head turns as the tower's own rotary table does."""

import json

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import Mistral3Config, Mistral3ForConditionalGeneration
from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding

from halo.models.draft.eagle3_head import Eagle3DraftHead, load_eagle3_head
from halo.models.draft.online_term import DraftForwardTerm

VOCAB, HIDDEN = 64, 32
YARN = {
    "rope_type": "yarn",
    "rope_theta": 1000000.0,
    "factor": 16.0,
    "original_max_position_embeddings": 16384,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
}
HEAD_CONFIG = {
    "hidden_size": HIDDEN,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "intermediate_size": 64,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 262144,
    "rope_theta": YARN["rope_theta"],
    "rope_parameters": YARN,
    "draft_vocab_size": VOCAB,
    "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 2, 3]},
}


def _policy() -> Mistral3ForConditionalGeneration:
    torch.manual_seed(0)
    config = Mistral3Config(
        text_config={
            "model_type": "ministral3",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": 64,
            "num_hidden_layers": 5,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 262144,
            "rope_parameters": {**YARN, "llama_4_scaling_beta": 0.1},
        },
        vision_config={
            "model_type": "pixtral",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "head_dim": 8,
            "image_size": 28,
            "patch_size": 14,
        },
        image_token_index=VOCAB - 1,
    )
    return Mistral3ForConditionalGeneration(config).train()


@pytest.fixture
def head_dir(tmp_path):
    torch.manual_seed(1)
    head = Eagle3DraftHead(HEAD_CONFIG, VOCAB)
    state = {name: param.detach().to(torch.bfloat16).contiguous() for name, param in head.named_parameters()}
    state["d2t"] = torch.zeros(VOCAB, dtype=torch.long)
    save_file(state, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(HEAD_CONFIG))
    return tmp_path


def _rows() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(2)
    ids = torch.randint(0, VOCAB - 1, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, :4] = 0
    return ids, mask


def _loss(model, ids, mask) -> torch.Tensor:
    return model(input_ids=ids, attention_mask=mask, labels=ids).loss


def test_the_composite_arms_the_capture_and_the_policy_is_untouched(head_dir):
    plain, hooked = _policy(), _policy()
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    term = DraftForwardTerm(hooked, head, head.tap_layers, chain_steps=3)
    ids, mask = _rows()
    _loss(plain, ids, mask).backward()
    _loss(hooked, ids, mask).backward()
    for (name, a), (_, b) in zip(plain.named_parameters(), hooked.named_parameters(), strict=True):
        assert (a.grad is None and b.grad is None) or torch.equal(a.grad, b.grad), name
    assert all(param.grad is not None and param.grad.abs().sum() > 0 for param in head.parameters())
    assert term.take_sums(torch.device("cpu")).positions.item() > 0


def test_a_no_grad_pass_through_the_composite_trains_nothing(head_dir):
    model = _policy()
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    term = DraftForwardTerm(model, head, head.tap_layers)
    ids, mask = _rows()
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask)
    assert all(param.grad is None for param in head.parameters())
    assert term.take_sums(torch.device("cpu")).positions.item() == 0


def test_lora_on_the_composite_trains_the_head(head_dir):
    model = get_peft_model(
        _policy(),
        LoraConfig(r=4, lora_alpha=8, target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"),
    )
    head, _ = load_eagle3_head(str(head_dir), None, target_vocab=VOCAB)
    term = DraftForwardTerm(model, head, head.tap_layers, deferred=True)
    ids, mask = _rows()
    _loss(model, ids, mask).backward()
    assert term.queued == 1
    term.run_queued()
    assert all(param.grad is not None for param in head.parameters())


def test_a_yarn_head_turns_as_the_towers_rotary_table():
    attention = Eagle3DraftHead(HEAD_CONFIG, VOCAB).midlayer.self_attn
    tower = _policy().config.text_config
    rotary = Ministral3RotaryEmbedding(tower)
    positions = torch.tensor([[0, 7, 300, 2047, 4000]])
    states = torch.randn(1, 4, 5, 8)
    cos, sin = rotary(states, positions)
    first, second = states.chunk(2, dim=-1)
    expected = states * cos.unsqueeze(1) + torch.cat([-second, first], -1) * sin.unsqueeze(1)
    assert attention.rope_scale == pytest.approx(1.0)  # mscale == mscale_all_dim
    assert torch.allclose(attention._rotate(states, positions), expected, atol=1e-5)
    unscaled = Eagle3DraftHead({**HEAD_CONFIG, "rope_parameters": None}, VOCAB).midlayer.self_attn
    assert not torch.allclose(unscaled._rotate(states, positions), expected, atol=1e-3)
