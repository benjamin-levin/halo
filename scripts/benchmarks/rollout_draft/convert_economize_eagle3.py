#!/usr/bin/env python
"""Write a public economize EAGLE-3 head in the layout vLLM's Eagle3LlamaForCausalLM and Halo's online head load:
one ``model.safetensors`` with ``fc``, ``midlayer.*``, ``norm``, ``lm_head``, ``d2t`` and ``t2d``, and a Llama
``config.json`` carrying the target text tower's shape and RoPE table (YaRN on Ministral 3), which economize's draft
layer reads from the model. The tensors are renamed only; no value changes.

    python scripts/benchmarks/rollout_draft/convert_economize_eagle3.py <out_dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

HEAD = "flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512"
HEAD_REV = "b6c41ad12780b5543aa6123798ec2fbd52e28391"
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REV = "fb3313d27dd71163eb24636a1845883489b542f2"


def convert(out: Path, head: str = HEAD, head_rev: str = HEAD_REV, base: str = BASE, base_rev: str = BASE_REV) -> dict:
    meta = json.loads(Path(hf_hub_download(head, "economize_config.json", revision=head_rev)).read_text())
    (technique,) = meta["techniques"]
    options = technique["config"]
    if technique["technique"] != "eagle3" or options["head"] != "own" or options["norm_before_residual"]:
        raise ValueError(f"{head}: not an own-head EAGLE-3 drafter of the vLLM layout: {technique}")
    text = json.loads(Path(hf_hub_download(base, "config.json", revision=base_rev)).read_text())["text_config"]
    state = load_file(hf_hub_download(head, "economize_model.safetensors", revision=head_rev))
    renamed = {}
    for key, value in state.items():
        name = key.removeprefix("eagle3.")
        renamed["midlayer." + name.removeprefix("layer.") if name.startswith("layer.") else name] = value.contiguous()
    layers = text["num_hidden_layers"]
    # economize's default taps (aux_layers null): the outputs of blocks 2, L/2 and L-3, vLLM's ids for the same states.
    taps = options["aux_layers"] or [2, layers // 2, layers - 3]
    # The table economize drafted with is the tower's own; the llama-4 query scale starts at 16,384 positions, past
    # every window this head serves, and vLLM's Llama draft layer has no such scale.
    rope = {k: v for k, v in text["rope_parameters"].items() if k != "llama_4_scaling_beta"}
    config = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "model_type": "llama",
        "hidden_size": text["hidden_size"],
        "intermediate_size": options["intermediate_size"] or text["intermediate_size"],
        "num_attention_heads": text["num_attention_heads"],
        "num_key_value_heads": text["num_key_value_heads"],
        "head_dim": text["head_dim"],
        "num_hidden_layers": 1,
        "rms_norm_eps": text["rms_norm_eps"],
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "max_position_embeddings": text["max_position_embeddings"],
        "rope_theta": rope["rope_theta"],
        "rope_parameters": rope,
        "tie_word_embeddings": False,
        "vocab_size": text["vocab_size"],
        "draft_vocab_size": int(renamed["lm_head.weight"].shape[0]),
        "target_hidden_size": text["hidden_size"],
        "eagle_config": {"eagle_aux_hidden_state_layer_ids": list(taps)},
        "dtype": "bfloat16",
        "source": {"head": head, "revision": head_rev, "base": base, "base_revision": base_rev},
    }
    out.mkdir(parents=True, exist_ok=True)
    save_file(renamed, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("out", type=Path)
    cli.add_argument("--head", default=HEAD)
    cli.add_argument("--head-revision", default=HEAD_REV)
    opts = cli.parse_args()
    print(json.dumps(convert(opts.out, opts.head, opts.head_revision), indent=1))
