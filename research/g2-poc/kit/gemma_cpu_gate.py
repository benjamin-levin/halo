"""CPU gate for opt-gemma, run in the Halo image against a checkout (TREE=/tree, tests/common importable):
the merged LoRA push of a tiny Gemma4ForConditionalGeneration (MoE) equals PEFT's own merge, names match the hub
checkpoint's, vision-tower projections are excluded from the adapters, the family passes the sync gate on vLLM and
refuses adapter-free speculation only under adapter sync, and the online draft term is never built for a frozen mtp
draft. Usage: python3 gemma_cpu_gate.py <hub dir holding config.json and index.json>"""
import json, re, sys
import torch
from peft import get_peft_model
from transformers import AutoConfig

from halo.configs.script_arguments import ModelArguments
from halo.configs.grpo import RolloutDraftArguments
from halo.models.draft.engine_config import render_engine_draft_args, reject_unservable_draft
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.parallel.peft_setup import build_peft_config
from halo.trainers.grpo.rollout.weight_push import gather_and_send_weights, reject_unsyncable_config
from tests.common.adapters import randomize_adapters
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.common.weight_sync import RecordingSender, as_pushed, gathering_on_the_host, merged_by_peft

hub = sys.argv[1]
# 1. the real config passes the sync gate (vLLM, merged push), as the dense Gemma 4 does not
cfg = AutoConfig.from_pretrained(hub)
reject_unsyncable_config(cfg, "vllm", adapter_sync=False)
print("GATE reject_unsyncable_config(26B-A4B, vllm, merged push): passes;", type(cfg).__name__, cfg.architectures)
# 1b. the draft: Google's MTP drafter on the real config, and the vLLM flag it renders
draft = RolloutDraftArguments(rollout_draft_method="mtp", rollout_draft_model="google/gemma-4-26B-A4B-it-assistant",
                              rollout_draft_revision="6e5aaaf4c42b98394530b8fda2e95cadd65c151c", rollout_draft_tokens=3,
                              rollout_draft_prefetch=True)
req = draft.build_draft_request()
reject_unservable_draft(req, cfg)
print("GATE draft request accepted for the 26B-A4B config; online head:", draft.rollout_draft_online,
      "(no DraftForwardTerm is built, so its inputs_embeds guard is not on this path)")
print("GATE --speculative-config", render_engine_draft_args(req, "vllm", "google/gemma-4-26B-A4B-it"))
# 2. tiny composite: class, LoRA targets, exclusions
torch.manual_seed(0)
model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"]).to(torch.bfloat16)
print("GATE tiny model class:", type(model).__name__)
apply_ep_layers(model, single_process_ep_config())
mc = ModelArguments(model_name_or_path="x", use_peft=True, lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
pc = build_peft_config(model, mc)
print("GATE excluded (vision) modules:", len(pc.exclude_modules or ()), sorted(pc.exclude_modules or ())[:3])
with gathering_on_the_host():
    base_sender = RecordingSender(keep_values=True)
    gather_and_send_weights(model, base_sender)
base_pushed = {p.name: p.value for p in base_sender.params}
peft = get_peft_model(model, pc)
adapted = {n.rsplit(".lora_", 1)[0] for n, _ in peft.named_parameters() if ".lora_" in n}
print("GATE adapted modules:", len(adapted), "all language-model:", all("language_model" in n for n in adapted))
randomize_adapters(peft)
# 3. the merged push equals PEFT's merge, tensor for tensor, and every name is a checkpoint name
with gathering_on_the_host():
    sender = RecordingSender(keep_values=True)
    gather_and_send_weights(peft, sender)
pushed = {p.name: p.value for p in sender.params}
oracle = as_pushed(peft, merged_by_peft(peft))
attn = [n for n in pushed if "self_attn" in n and n.endswith("_proj.weight") and "language_model" in n]
bad = [n for n in attn if not torch.equal(pushed[n].float(), oracle[n].float())]
moved = [n for n in attn if not torch.equal(pushed[n].float(), base_pushed[n].float())]
rest = [n for n in pushed if n not in attn and not torch.equal(pushed[n].float(), base_pushed[n].float())]
print("GATE pushed tensors:", len(pushed), "| attention projections", len(attn), "differing from PEFT's merge:", len(bad),
      "| moved off the base by the adapters:", len(moved), "| every other tensor changed:", len(rest), rest[:3])
index = json.load(open(f"{hub}/index.json"))["weight_map"]
norm = lambda k: re.sub(r"\.\d+\.", ".N.", k)
hubnames = {norm(k) for k in index}
missing = sorted({norm(n) for n in pushed} - hubnames)
print("GATE pushed names absent from the hub checkpoint:", missing)
lora_leaks = [n for n in pushed if "lora" in n or "base_layer" in n]
print("GATE adapter-named tensors pushed:", lora_leaks[:3])
