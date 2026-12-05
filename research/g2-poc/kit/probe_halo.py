"""CPU-side checks of the Halo trainer stack (the image's own python, cwd /workspace). No GPU.
Usage: python3 probe_halo.py <config.yaml> <arms JSON: {arm: [overrides]}> <head> <head revision> [--no-head]
Each arm's config parses as the launch passes it, and the config's dataset has the fields it names (first row)."""

import ctypes
import json
import sys
import traceback


def section(name):
    print(f"\n=== halo: {name}", flush=True)


def guarded(fn, *a):
    try:
        fn(*a)
    except BaseException:  # noqa: BLE001  (SystemExit from an argument parser counts as a failure here)
        print("FAIL", traceback.format_exc()[-3000:])


def stack():
    import torch
    import transformers
    import trl

    print("INFO python", sys.executable, sys.version.split()[0])
    print("INFO torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__,
          "trl", trl.__version__)
    v = ctypes.c_int()
    ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(v))
    maps = sorted({line.split()[-1] for line in open("/proc/self/maps") if "libnccl" in line})
    print("INFO trainer ncclGetVersion", v.value, "mapped", maps)
    for mod in ("flash_attn", "tensorboard"):
        try:
            m = __import__(mod)
            print("PASS import", mod, getattr(m, "__version__", ""))
        except Exception as e:  # noqa: BLE001
            print("FAIL import", mod, e)


def script_imports():
    import importlib.util

    spec = importlib.util.spec_from_file_location("online_script", "scripts/training/grpo/online.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print("PASS scripts/training/grpo/online.py imports (main not run)")


def parse_arm(config_path, arm, overrides):
    from transformers import AutoConfig
    from trl import GRPOConfig

    from halo.configs.grpo_online import OnlineGRPOScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.models.draft.engine_config import reject_unservable_draft

    parser = HaloArgumentParser((OnlineGRPOScriptArguments, GRPOConfig, ModelArguments, ParallelismArguments))
    # use_cpu only here: TrainingArguments refuses bf16 on a host with no GPU. The launch never passes it.
    argv = [config_path, "--output_dir=/tmp/probe-out", "--vllm_server_port=8000", *overrides, "--use_cpu=true"]
    args, grpo, model_args, par = parser.parse_dict(parser.load_values(argv))
    print(f"PASS {arm}: config parses ({len(overrides)} overrides)")
    print(f"INFO {arm}: model={model_args.model_name_or_path}@{model_args.model_revision} attn={model_args.attn_implementation} "
          f"bs={grpo.per_device_train_batch_size} gens={grpo.num_generations} max_steps={grpo.max_steps} "
          f"completion={grpo.max_completion_length} seed={grpo.seed} is_corr={grpo.vllm_importance_sampling_correction} "
          f"report_to={grpo.report_to} draft={args.rollout_draft_method} online={args.rollout_draft_online} "
          f"draft_lr={args.rollout_draft_learning_rate}")
    cfg = AutoConfig.from_pretrained(model_args.model_name_or_path, revision=model_args.model_revision)
    request = args.build_draft_request()
    if request is not None:
        reject_unservable_draft(request, cfg)
    print(f"PASS {arm}: draft request {request} accepted for {cfg.model_type} "
          f"(layers={cfg.num_hidden_layers}, tie_word_embeddings={cfg.tie_word_embeddings})")


def data(config_path):
    import yaml
    from datasets import load_dataset

    cfg = yaml.safe_load(open(config_path))
    spec = cfg["dataset"]
    name, _, split = spec.partition("@")
    name, _, subset = name.partition(":")
    if spec.endswith((".jsonl", ".json")):
        rows = load_dataset("json", data_files=spec, split="train", streaming=True)
    else:
        rows = load_dataset(name, subset or None, split=split or "train", streaming=True)
    row = next(iter(rows))
    fields = [cfg.get("prompt_field", "prompt"), cfg.get("answer_field", "answer")]
    missing = [f for f in fields if f not in row]
    print("FAIL" if missing else "PASS", f"dataset {spec}: first row has {fields}" + (f", missing {missing}" if missing else ""),
          f"(columns {sorted(row)})")
    print("INFO prompt:", repr(str(row.get(fields[0]))[:300]), "| answer:", repr(str(row.get(fields[1]))[:80]))


def head(name, revision):
    import torch

    from halo.models.draft.eagle3_head import default_tap_layers, load_eagle3_head
    from halo.models.draft.online_term import DraftForwardTerm  # noqa: F401  (import check)

    target_vocab = 151936
    h, config = load_eagle3_head(name, revision, target_vocab=target_vocab)
    taps = h.tap_layers or default_tap_layers(36)
    n = sum(p.numel() for p in h.parameters())
    targets = torch.arange(h.d2t.numel()) + h.d2t
    ok = bool((targets >= 0).all() and (targets < target_vocab).all() and targets.unique().numel() == targets.numel())
    print(f"PASS head {name}@{revision[:8]} loads strictly; {n / 1e6:.1f}M params; taps {taps} "
          f"({'config' if h.tap_layers else 'default'}); arch {config.get('architectures')}")
    print("PASS" if ok else "FAIL", "d2t maps the 32000 draft ids to distinct in-vocabulary target ids")
    with torch.no_grad():
        logits = h(torch.randn(1, 8, 3 * 2560), torch.randn(1, 8, 2560), torch.arange(8)[None], torch.ones(1, 8, dtype=torch.bool))
    print("PASS head forward on CPU ->", tuple(logits.shape))
    print("INFO pushed tensor names:", [k for k, _ in h.named_engine_tensors()])


if __name__ == "__main__":
    config_path, arms, head_name, head_rev = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]
    section("stack")
    guarded(stack)
    section("script imports")
    guarded(script_imports)
    for arm, overrides in arms.items():
        section(f"config {arm} ({config_path})")
        guarded(parse_arm, config_path, arm, overrides)
    section(f"data ({config_path})")
    guarded(data, config_path)
    if "--no-head" not in sys.argv:
        section("eagle3 head")
        guarded(head, head_name, head_rev)
