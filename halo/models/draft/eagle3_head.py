"""A trainable EAGLE-3 draft head in the checkpoint layout vLLM's ``Eagle3LlamaForCausalLM`` loads: ``fc`` over the
target's tapped hidden states, one Llama decoder layer reading ``[embed(token t+1), fc(taps at t)]``, the output norm
and a draft-vocabulary ``lm_head`` whose ids map to the target's through ``d2t``."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# The checkpoint's draft-to-target id offsets, its target-vocabulary membership mask (the engine skips it) and the input
# embedding a release may ship in place of the target's. None of them trains.
_FROZEN_KEYS = ("d2t", "t2d", "embed_tokens.weight")
_EMBEDDING_KEY = "embed_tokens.weight"
_WEIGHTS_FILE = "model.safetensors"


def default_tap_layers(num_layers: int) -> tuple[int, ...]:
    """vLLM's default EAGLE-3 taps: the residual stream entering layers 2, L/2 and L-3."""
    return (2, num_layers // 2, num_layers - 3)


class _RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        variance = hidden.float().pow(2).mean(-1, keepdim=True)
        return (hidden.float() * torch.rsqrt(variance + self.eps)).to(hidden.dtype) * self.weight.to(hidden.dtype)


def _rope_field(config: dict, name: str, default: float) -> float:
    """A RoPE field off the config's top level or its ``rope_parameters`` (transformers 5's home for them)."""
    return config.get(name) or (config.get("rope_parameters") or {}).get(name) or default


def _rope_scaling(config: dict) -> dict | None:
    """The config's RoPE scaling (``rope_parameters`` or ``rope_scaling``), None for an unscaled table."""
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    return rope if rope.get("rope_type", rope.get("type", "default")) != "default" else None


def _scaled_inv_freq(rope: dict, hidden: int, heads: int, head_dim: int, theta: float) -> tuple[torch.Tensor, float]:
    """A scaled table's frequencies and its cos/sin factor, from transformers' own initializer for its type."""
    rope = {**rope, "rope_theta": theta}
    window = int(rope.get("original_max_position_embeddings", 4096) * rope.get("factor", 1.0))
    config = LlamaConfig(
        hidden_size=hidden,
        num_attention_heads=heads,
        head_dim=head_dim,
        rope_parameters=rope,
        max_position_embeddings=window,
    )
    return ROPE_INIT_FUNCTIONS[rope.get("rope_type", rope.get("type"))](config, None)


class _DraftAttention(nn.Module):
    """Llama attention over ``[embedding, hidden]``. RoPE rotates the first ``rotary_dim`` channels of each head
    (``partial_rotary_factor``, as Qwen3.5 heads rotate a quarter) and passes the rest through."""

    def __init__(
        self,
        hidden: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        rope_theta: float,
        rotary_dim: int,
        scaled: dict | None = None,
    ):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim, self.rotary_dim = heads, kv_heads, head_dim, rotary_dim
        self.q_proj = nn.Linear(2 * hidden, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(2 * hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(2 * hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)
        inv_freq = 1.0 / rope_theta ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim)
        self.rope_scale = 1.0
        if scaled is not None:  # a scaled table (YaRN on Ministral 3), as transformers and the engine build it
            inv_freq, self.rope_scale = _scaled_inv_freq(scaled, hidden, heads, head_dim, rope_theta)
        self.register_buffer("inv_freq", inv_freq.float(), persistent=False)

    def _rotate(self, states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        angles = positions.float().unsqueeze(-1) * self.inv_freq
        cos, sin = torch.cat([angles, angles], -1).cos(), torch.cat([angles, angles], -1).sin()
        cos, sin = cos * self.rope_scale, sin * self.rope_scale
        rotary, passed = states[..., : self.rotary_dim], states[..., self.rotary_dim :]
        first, second = rotary.chunk(2, dim=-1)
        turned = torch.cat([-second, first], dim=-1)
        rotary = (rotary.float() * cos.unsqueeze(1) + turned.float() * sin.unsqueeze(1)).to(states.dtype)
        return torch.cat([rotary, passed], dim=-1)

    def forward(
        self, hidden: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor, cache: list[tuple[torch.Tensor, ...]]
    ) -> torch.Tensor:
        """Appends this step's keys and values to ``cache`` and attends over every step's, as ``mask`` allows."""
        batch, length, _ = hidden.shape
        q = self.q_proj(hidden).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = self._rotate(q, positions), self._rotate(k, positions)
        cache.append((k, v))
        keys, values = torch.cat([kv[0] for kv in cache], 2), torch.cat([kv[1] for kv in cache], 2)
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, enable_gqa=self.heads != self.kv_heads)
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, -1))


class _DraftMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class _DraftLayer(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        hidden, eps = config["hidden_size"], config["rms_norm_eps"]
        heads = config["num_attention_heads"]
        self.input_layernorm = _RMSNorm(hidden, eps)
        self.hidden_norm = _RMSNorm(hidden, eps)
        head_dim = config.get("head_dim") or hidden // heads
        self.self_attn = _DraftAttention(
            hidden,
            heads,
            config.get("num_key_value_heads", heads),
            head_dim,
            _rope_field(config, "rope_theta", 10000.0),
            int(head_dim * _rope_field(config, "partial_rotary_factor", 1.0)),
            _rope_scaling(config),
        )
        self.post_attention_layernorm = _RMSNorm(hidden, eps)
        self.mlp = _DraftMLP(hidden, config["intermediate_size"])
        self.norm_before_residual = bool(config.get("norm_before_residual", False))


class Eagle3DraftHead(nn.Module):
    """``forward(taps, next_embeds, positions, keys_valid)`` returns the first draft step's draft-vocabulary logits:
    index ``t`` reads the taps at ``t`` and the embedding of token ``t+1`` and predicts token ``t+2``, as the engine
    does. ``keys_valid`` masks the padding a row's attention must not read. ``step`` and ``logits`` run the later
    steps, each reading the previous step's residual in place of the taps."""

    def __init__(self, config: dict, target_vocab: int):
        super().__init__()
        hidden = config["hidden_size"]
        layer_ids = (config.get("eagle_config") or {}).get("eagle_aux_hidden_state_layer_ids")
        self.tap_layers: tuple[int, ...] | None = tuple(layer_ids) if layer_ids else None
        target_hidden = config.get("target_hidden_size", hidden)
        self.fc = nn.Linear(3 * target_hidden, hidden, bias=False)
        self.midlayer = _DraftLayer(config)
        self.norm = _RMSNorm(hidden, config["rms_norm_eps"])
        draft_vocab = config.get("draft_vocab_size") or target_vocab
        self.lm_head = nn.Linear(hidden, draft_vocab, bias=False)
        self.target_vocab = target_vocab
        self.register_buffer("d2t", torch.zeros(draft_vocab, dtype=torch.long))
        # The head's own input embedding where its release ships one, which the engine then drafts with.
        self.register_buffer("embed_tokens", None)

    def step(
        self,
        embeds: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        mask: torch.Tensor,
        cache: list[tuple[torch.Tensor, ...]],
    ) -> torch.Tensor:
        """One draft step over ``[embeds, hidden]``: the residual stream it ends with, before the output norm, which the
        next step reads as ``hidden`` (the first step reads ``fc(taps)``)."""
        layer = self.midlayer
        normed = layer.hidden_norm(hidden)
        residual = normed if layer.norm_before_residual else hidden
        attended = layer.self_attn(torch.cat([layer.input_layernorm(embeds), normed], -1), positions, mask, cache)
        residual = attended + residual
        return layer.mlp(layer.post_attention_layernorm(residual)) + residual

    def logits(self, prenorm: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(prenorm))

    def forward(
        self, taps: torch.Tensor, next_embeds: torch.Tensor, positions: torch.Tensor, keys_valid: torch.Tensor
    ) -> torch.Tensor:
        length = taps.size(1)
        causal = torch.ones(length, length, dtype=torch.bool, device=taps.device).tril()
        mask = (causal & keys_valid[:, None, :]).unsqueeze(1)
        return self.logits(self.step(next_embeds, self.fc(taps), positions, mask, []))

    def draft_target_ids(self) -> torch.Tensor:
        """The target-vocabulary id of each draft id."""
        return torch.arange(self.d2t.numel(), device=self.d2t.device) + self.d2t

    def draft_targets(self, target_ids: torch.Tensor) -> torch.Tensor:
        """Target-vocabulary ids as draft ids, ``LABEL_IGNORE_INDEX`` where the draft vocabulary lacks the token."""
        draft_ids = torch.arange(self.d2t.numel(), device=self.d2t.device)
        to_draft = torch.full((self.target_vocab,), LABEL_IGNORE_INDEX, dtype=torch.long, device=self.d2t.device)
        to_draft[self.draft_target_ids()] = draft_ids
        return to_draft[target_ids]

    def named_engine_tensors(self) -> list[tuple[str, torch.Tensor]]:
        """The trained tensors under the checkpoint's keys, which the engine's draft loader reads, at its bf16."""
        return [(name, param.detach().to(torch.bfloat16)) for name, param in self.named_parameters()]


def load_eagle3_head(source: str, revision: str | None, *, target_vocab: int) -> tuple[Eagle3DraftHead, dict]:
    """The head stored at ``source`` (a directory or Hub id) in fp32, and its config. Raises on a key the head does not
    build or one it builds that the checkpoint lacks, as a half-loaded head would draft garbage."""
    directory = Path(source) if Path(source).is_dir() else Path(snapshot_download(source, revision=revision))
    config = json.loads((directory / "config.json").read_text())
    head = Eagle3DraftHead(config, target_vocab)
    state = load_file(str(directory / _WEIGHTS_FILE))
    stored = {key: value for key, value in state.items() if key not in _FROZEN_KEYS}
    built = dict(head.named_parameters())
    missing, unbuilt = sorted(set(built) - set(stored)), sorted(set(stored) - set(built))
    if missing or unbuilt:
        raise ValueError(
            f"The EAGLE-3 checkpoint {source} does not hold the head this toolkit trains: missing {missing}, unbuilt "
            f"{unbuilt}. Train a head of the vLLM Eagle3LlamaForCausalLM layout (fc, midlayer.*, norm, lm_head, d2t)."
        )
    with torch.no_grad():
        for name, param in built.items():
            param.copy_(stored[name].float())
        if "d2t" in state:
            head.d2t.copy_(state["d2t"])
    if _EMBEDDING_KEY in state:
        head.embed_tokens = state[_EMBEDDING_KEY]
    return head, config
