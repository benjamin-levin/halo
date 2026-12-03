"""What the rollout server drafts with (``DraftRequest``), the launch arguments each engine takes for it, and the
family checks that refuse a draft the served model cannot run."""

from __future__ import annotations

import json
from typing import Literal, NamedTuple, get_args

from halo.models.attention.layout import LINEAR_ATTENTION_LAYER_TYPE
from halo.models.introspection.config_access import text_config
from halo.models.mtp.spec import declared_tail_fields

DraftMethod = Literal["eagle3", "eagle", "mtp", "ngram", "draft_model", "dflash"]
DRAFT_METHODS: tuple[str, ...] = get_args(DraftMethod)
# The methods that need a draft checkpoint of their own; ``mtp`` takes one optionally (else the served base's tail),
# ``ngram`` none.
CHECKPOINT_METHODS = frozenset({"eagle3", "eagle", "draft_model", "dflash"})
# Methods whose drafter proposes a block in one forward, so it drafts a chain of at most its trained block length.
CHAIN_LIMITS: dict[str, int] = {"dflash": 15}

# Each engine's spelling of a method on its launch and on /server_info. vLLM reports a family's MTP under its own
# name (``qwen3_5_mtp``), so any ``*_mtp`` reads as ``mtp``; SGLang drafts an MTP tail as EAGLE or NEXTN, and an
# EAGLE-1 head as EAGLE too, told apart by its draft path (the SGLang client reads it).
VLLM_METHOD_NAMES: dict[str, str] = {
    "eagle3": "eagle3",
    "eagle": "eagle",
    "mtp": "mtp",
    "ngram": "ngram",
    "draft_model": "draft_model",
    "dflash": "dflash",
}
SGLANG_METHOD_NAMES: dict[str, str] = {
    "eagle3": "EAGLE3",
    "mtp": "EAGLE",
    "ngram": "NGRAM",
    "draft_model": "STANDALONE",
    "dflash": "DFLASH",
    "eagle": "EAGLE",
}


class DraftRequest(NamedTuple):
    """The draft a run expects its rollout servers to serve. ``num_tokens`` is the chain depth k (SGLang's
    ``speculative_num_steps``), ``topk`` the branches per draft step (SGLang's tree; vLLM drafts a chain) and
    ``tree_tokens`` SGLang's verify budget per sequence. ``per_batch_tokens`` is vLLM's dynamic schedule, inclusive
    ``(first batch size, last batch size, k)`` ranges."""

    method: DraftMethod
    model: str | None = None
    revision: str | None = None
    num_tokens: int = 3
    topk: int = 1
    tree_tokens: int | None = None
    ngram_max: int = 4
    per_batch_tokens: tuple[tuple[int, int, int], ...] = ()

    @property
    def most_tokens(self) -> int:
        """The deepest chain the server drafts at any batch size: the schedule's deepest where one is set, since
        ``num_tokens`` only caps it."""
        return max(k for _, _, k in self.per_batch_tokens) if self.per_batch_tokens else self.num_tokens


def normalize_served_method(name: str | None, names: dict[str, str]) -> str | None:
    """``name`` as an engine reported it, in ``DraftMethod`` spelling where it is one; another method stays as given."""
    if name is None:
        return None
    if name.endswith("_mtp"):
        return "mtp"
    if name == "ngram_gpu":
        return "ngram"
    if name == "NEXTN":
        return "mtp"
    return next((method for method, spelled in names.items() if spelled == name), name)


def build_vllm_speculative_config(request: DraftRequest) -> dict:
    """The ``--speculative-config`` JSON object (``VLLM_SPECULATIVE_CONFIG`` of the compose service)."""
    if request.topk != 1 or request.tree_tokens is not None:
        raise ValueError(
            f"rollout_draft_topk={request.topk} and rollout_draft_tree_tokens={request.tree_tokens} shape a draft "
            "tree, and vLLM 0.32.0's --speculative-config drafts a chain. Serve the tree on SGLang, or set "
            "rollout_draft_topk: 1 and leave rollout_draft_tree_tokens unset."
        )
    config: dict = {"method": VLLM_METHOD_NAMES[request.method], "num_speculative_tokens": request.most_tokens}
    if request.model is not None:
        config["model"] = request.model
    if request.revision is not None:
        config["revision"] = request.revision
    if request.method == "ngram":
        config.update(prompt_lookup_max=request.ngram_max, prompt_lookup_min=1)
    if request.per_batch_tokens:
        config["num_speculative_tokens_per_batch_size"] = [list(entry) for entry in request.per_batch_tokens]
    return config


def build_sglang_speculative_args(request: DraftRequest, served_model: str) -> list[str]:
    """SGLang's launch flags for ``request``; an MTP tail drafts from ``served_model``, the base the server loads."""
    if request.per_batch_tokens:
        raise ValueError(
            "rollout_draft_shape: auto sets a per-batch-size depth schedule, which only vLLM's "
            "num_speculative_tokens_per_batch_size takes. Serve on vLLM, or set rollout_draft_shape: fixed."
        )
    args = ["--speculative-algorithm", SGLANG_METHOD_NAMES[request.method]]
    draft_path = served_model if request.method == "mtp" and request.model is None else request.model
    if draft_path is not None:
        args += ["--speculative-draft-model-path", draft_path]
    if request.revision is not None:
        args += ["--speculative-draft-model-revision", request.revision]
    tree_tokens = request.tree_tokens if request.tree_tokens is not None else request.num_tokens + 1
    args += [
        "--speculative-num-steps",
        str(request.num_tokens),
        "--speculative-eagle-topk",
        str(request.topk),
        "--speculative-num-draft-tokens",
        str(tree_tokens),
    ]
    return args


def render_engine_draft_args(request: DraftRequest, backend: str, served_model: str) -> str:
    """What a launch passes for ``request``: vLLM's ``--speculative-config`` JSON, or SGLang's flags as one line."""
    if backend == "vllm":
        return json.dumps(build_vllm_speculative_config(request), separators=(",", ":"))
    return " ".join(build_sglang_speculative_args(request, served_model))


def reject_unservable_draft(request: DraftRequest, config) -> None:
    """Refuses a draft the served family cannot run, before any server is read."""
    text = text_config(config)
    model_type = getattr(config, "model_type", None)
    if request.method == "mtp" and request.model is None and not declared_tail_fields(config):
        raise ValueError(
            f"rollout_draft_method: mtp drafts with the multi-token-prediction tail of the served checkpoint, and the "
            f"{model_type!r} config declares none. Use rollout_draft_method: eagle3 with a draft checkpoint, or ngram."
        )
    if request.method == "ngram" and LINEAR_ATTENTION_LAYER_TYPE in (getattr(text, "layer_types", None) or ()):
        raise ValueError(
            f"rollout_draft_method: ngram on {model_type!r}, whose linear-attention layers the engines' n-gram "
            f"verify corrupts with no error. Use rollout_draft_method: mtp or eagle3."
        )
