#!/usr/bin/env python
"""Print the rollout server's draft launch arguments for a GRPO config's ``rollout_draft_*`` keys: vLLM's
``--speculative-config`` JSON (``VLLM_SPECULATIVE_CONFIG`` of the compose service) or SGLang's flags. Under
``rollout_draft_shape: auto`` it also prints the depth it picked per batch size and the modelled speedup.

    python scripts/inference/rollout_draft_args.py <config.yaml> [--backend vllm|sglang] [--set key=value ...]
"""

import argparse
import sys
from dataclasses import fields

import yaml
from transformers import AutoConfig

from halo.configs.grpo import RolloutDraftArguments
from halo.models.draft.engine_config import reject_unservable_draft, render_engine_draft_args
from halo.models.draft.verify_cost import (
    DraftAcceptance,
    build_model_cost,
    require_gpu_roofline,
    round_speedup,
)

_DRAFT_KEYS = frozenset(field.name for field in fields(RolloutDraftArguments))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="A GRPO config YAML holding rollout_draft_* keys and model_name_or_path.")
    parser.add_argument(
        "--backend", choices=("vllm", "sglang"), default="vllm", help="The engine whose launch arguments to print."
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="Override a key, as a CLI override would."
    )
    cli = parser.parse_args()
    with open(cli.config) as handle:
        values = yaml.safe_load(handle) or {}
    for override in cli.set:
        key, _, value = override.partition("=")
        values[key] = yaml.safe_load(value)
    draft_args = RolloutDraftArguments(**{key: value for key, value in values.items() if key in _DRAFT_KEYS})
    model = values["model_name_or_path"]
    model_config = AutoConfig.from_pretrained(model, revision=values.get("model_revision"))
    request = draft_args.build_draft_request(model_config)
    if request is None:
        sys.exit(f"{cli.config} names no rollout_draft_method.")
    reject_unservable_draft(request, model_config)
    print(render_engine_draft_args(request, cli.backend, model))
    if request.per_batch_tokens:
        gpu = require_gpu_roofline(draft_args.rollout_draft_gpu)
        cost = build_model_cost(model_config)
        acceptance = DraftAcceptance(
            draft_args.rollout_draft_first_acceptance, draft_args.rollout_draft_later_acceptance
        )
        for first, last, depth in request.per_batch_tokens:
            modelled = round_speedup(gpu, cost, first, acceptance, depth)
            fixed = round_speedup(gpu, cost, first, acceptance, draft_args.rollout_draft_tokens)
            print(
                f"# batch {first}-{last}: k={depth}, modelled {modelled:.2f}x at batch {first} "
                f"(k={draft_args.rollout_draft_tokens}: {fixed:.2f}x)",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
