"""CPU-side checks of the vLLM 0.32.0 venv (run through vllm_env.sh). Each check prints PASS/FAIL/INFO lines; nothing
needs a GPU. Usage: vllm_env.sh python probe_vllm.py <served-model> <server args as JSON list>"""

import ctypes
import importlib
import importlib.util
import inspect
import json
import os
import pathlib
import re
import sys
import traceback


def section(name):
    print(f"\n=== vllm: {name}", flush=True)


def guarded(fn):
    try:
        fn()
    except Exception:  # noqa: BLE001
        print("FAIL", traceback.format_exc()[-2500:])


def stack():
    import torch
    import transformers
    import vllm

    print("INFO python", sys.executable, sys.version.split()[0])
    print("INFO vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.version.cuda,
          "transformers", transformers.__version__)
    print("PASS" if vllm.__version__ == "0.32.0" else "FAIL", "vllm build is 0.32.0")
    print("INFO torch file", torch.__file__)
    so = os.environ.get("VLLM_NCCL_SO_PATH")
    v = ctypes.c_int()
    ctypes.CDLL(so).ncclGetVersion(ctypes.byref(v))
    print("INFO VLLM_NCCL_SO_PATH", so, "ncclGetVersion", v.value)
    # Which libnccl torch itself mapped (the server's own collectives; the weight transfer dlopens VLLM_NCCL_SO_PATH).
    maps = [line.split()[-1] for line in open("/proc/self/maps") if "libnccl" in line]
    print("INFO libnccl mapped after torch import:", sorted(set(maps)))
    leaked = [line.split()[-1] for line in open("/proc/self/maps") if "dist-packages/torch" in line]
    print("PASS" if not leaked else "FAIL", "no Halo-image torch libs mapped in the vLLM process", sorted(set(leaked))[:3])


def patches():
    import vllm.envs as envs
    import vllm.model_executor.model_loader.reload.layerwise  # noqa: F401  (fires the sitecustomize hook)
    import vllm.distributed.weight_transfer.nccl_engine  # noqa: F401

    ident = envs.environment_variables.get("VLLM_HALO_PATCHES")
    row = ident() if ident else None
    print("INFO VLLM_HALO_PATCHES =", row)
    print("PASS" if row and row.startswith("0.32.0|") else "FAIL", "identity row names build 0.32.0 (trainer preflight)")
    from halo.weight_sync.transport.nccl_library import ncclUniqueId as shim  # the /opt/nccl_compat shim
    from vllm.distributed.device_communicators.pynccl_wrapper import ncclUniqueId

    print("PASS" if shim is ncclUniqueId else "FAIL", "ncclUniqueId pickle shim")


def eagle3_taps():
    from vllm.model_executor.models import qwen3
    from vllm.model_executor.models.interfaces import SupportsEagle3
    from vllm.model_executor.models.registry import ModelRegistry

    archs = set(ModelRegistry.get_supported_archs())
    for arch in ("Qwen3ForCausalLM", "Eagle3LlamaForCausalLM", "LlamaForCausalLMEagle3"):
        print("PASS" if arch in archs else "FAIL", f"registry has {arch}")
    from vllm.model_executor.models import interfaces

    check = getattr(interfaces, "supports_eagle3", None)
    ok = check(qwen3.Qwen3ForCausalLM) if check else all(
        hasattr(qwen3.Qwen3ForCausalLM, n) for n in ("set_aux_hidden_state_layers", "get_eagle3_default_aux_hidden_state_layers"))
    print("PASS" if ok else "FAIL", "Qwen3ForCausalLM supports EAGLE-3", "(supports_eagle3)" if check else "(by methods)")
    del SupportsEagle3
    # Where the aux (tap) hidden states come from and which layers are the default: every line naming "aux" in the
    # target models Qwen3 builds on, the V2 runner's EAGLE speculator and the speculative config.
    root = pathlib.Path(importlib.util.find_spec("vllm").origin).parent
    files = [root / "model_executor/models" / f for f in ("qwen3.py", "qwen2.py", "llama.py", "interfaces.py")]
    files += sorted((root / "v1/worker/gpu/spec_decode").rglob("*.py")) + [root / "config/speculative.py"]
    for path in files:
        if not path.exists():
            continue
        lines = path.read_text().splitlines()
        for n, line in enumerate(lines, 1):
            if "aux" in line and not line.strip().startswith("#"):
                print(f"INFO {path.relative_to(root)}:{n}: {line.strip()[:160]}")
    num_layers = 36  # Qwen3-4B
    print(f"INFO core default taps for L={num_layers}: {(2, num_layers // 2, num_layers - 3)}")


def drafter_loader():
    from vllm.model_executor.models import llama_eagle3

    src = inspect.getsource(llama_eagle3)
    i = src.find("def load_weights")
    print("INFO llama_eagle3 load_weights (model-level, name mapping):")
    for chunk in re.finditer(r"def load_weights\(", src):
        body = src[chunk.start(): chunk.start() + 1800]
        print("\n".join("    " + l for l in body.splitlines()[:40]))
        print("    ...")
    del i
    for path in ("vllm/transformers_utils/configs/eagle.py", "vllm/config/speculative.py"):
        p = pathlib.Path(importlib.util.find_spec("vllm").origin).parent.parent / path
        if p.exists():
            for n, line in enumerate(p.read_text().splitlines(), 1):
                if "Eagle3" in line or "eagle_aux_hidden_state_layer_ids" in line:
                    print(f"INFO {path}:{n}: {line.strip()}")


def draft_route():
    root = pathlib.Path(importlib.util.find_spec("vllm").origin).parent
    hits = []
    for p in root.rglob("*.py"):
        text = p.read_text(errors="ignore")
        if "start_draft_weight_update" in text or "supports_draft_weight_updates" in text:
            for n, line in enumerate(text.splitlines(), 1):
                if "draft_weight_update" in line:
                    hits.append(f"{p.relative_to(root)}:{n}: {line.strip()}")
    print("PASS" if any("start_draft_weight_update" in h for h in hits) else "FAIL", "route /start_draft_weight_update present")
    for h in hits[:30]:
        print("INFO", h)
    from vllm.v1.worker.gpu_worker import Worker

    if hasattr(Worker, "supports_draft_weight_updates"):
        print("INFO Worker.supports_draft_weight_updates:\n" +
              "\n".join("    " + l for l in inspect.getsource(Worker.supports_draft_weight_updates).splitlines()[:25]))


def server_args():
    model, args = sys.argv[1], json.loads(sys.argv[2])
    try:
        from vllm.utils.argparse_utils import FlexibleArgumentParser
    except ImportError:
        from vllm.utils import FlexibleArgumentParser
    # No GPU here: vLLM's DeviceConfig refuses to build its CLI defaults without a device, so its device inference is
    # stubbed for this parse only (flags and JSON are still checked; no engine config is built).
    import vllm.config.device as device

    device.DeviceConfig.__post_init__ = lambda self, *a, **k: None
    from vllm.engine.arg_utils import AsyncEngineArgs

    make_arg_parser = None
    for modname in ("vllm.entrypoints.openai.cli_args", "vllm.entrypoints.openai.api_server.cli_args",
                    "vllm.entrypoints.cli_args", "vllm.entrypoints.openai.server.cli_args"):
        try:
            make_arg_parser = importlib.import_module(modname).make_arg_parser
            break
        except (ImportError, AttributeError):
            continue
    if make_arg_parser is None:
        root = pathlib.Path(importlib.util.find_spec("vllm").origin).parent
        for p in sorted(root.joinpath("entrypoints").rglob("*.py")):
            if "def make_arg_parser" in p.read_text(errors="ignore"):
                modname = "vllm." + ".".join(p.relative_to(root).with_suffix("").parts)
                make_arg_parser = importlib.import_module(modname).make_arg_parser
                break
    print("INFO make_arg_parser from", make_arg_parser.__module__)

    parser = make_arg_parser(FlexibleArgumentParser())
    ns = parser.parse_args([model, *args]) if any(a.dest == "model_tag" for a in parser._actions) else parser.parse_args(["--model", model, *args])
    engine = AsyncEngineArgs.from_cli_args(ns)
    print("PASS server args parse:", " ".join(args)[:300])
    print("INFO speculative_config:", engine.speculative_config, "| weight_transfer_config:",
          getattr(engine, "weight_transfer_config", None), "| max_model_len:", engine.max_model_len,
          "| revision:", engine.revision)


if __name__ == "__main__":
    if sys.argv[3:] == ["args-only"]:
        section("server args")
        guarded(server_args)
        sys.exit(0)
    for name, fn in (("stack", stack), ("patches", patches), ("eagle3 taps", eagle3_taps),
                     ("drafter loader", drafter_loader), ("draft route", draft_route), ("server args", server_args)):
        section(name)
        guarded(fn)
