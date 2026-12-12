"""CPU gate for the gemma_full* settings (opt-gemma full fine-tune, 4x H200: vLLM on GPU 0, 3 trainer ranks at EP1 +
FSDP2 ZeRO-3), run in the Halo image with cwd = PYTHONPATH = the tree an arm runs (no GPU). kit/gemma_full_gate.sh
drives it in local Docker.

    python3 gemma_full_gate.py parse <arm> <setting> <hub_dir> [config]   # one arm's launch line, its tree's own code
    python3 gemma_full_gate.py plan <hub_dir>                             # (head tree) launch lines + file checks

`parse` reads the launch line the kit builds (e2e_common.plan_entry_cmd) and HALO_ROLLOUT_DRAFT from the environment,
as torchrun's ranks would, through that tree's own parser, then on the resolved arguments: the ParallelismConfig the
script builds (parallelism_config_from_args), the base-commit key check, the trainer's multi-rank prefetch refusal
(_refuse_unservable_prefetch, on the head tree), the weight sync's stock-tree refusal (_reject_stock_tree, through
reject_unsyncable_model on a tiny Gemma 4 MoE wrapped exactly when the resolved config wraps), the sync gate on the
release's own config.json (hub_dir), the draft request, and the batch geometry at 3 ranks. `config` overrides the
config path (the base tree reads the head's file, which hfjob_run.py copies in unchanged)."""

import json
import os
import shlex
import sys
import types

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
import e2e_common as ec  # noqa: E402

SETTINGS = [n for n in ec.SETTINGS if n.startswith("gemma_full")]
WORLD = 3
# The LoRA main's file: the full config keeps its task, reward, template, lengths and steps; only these may differ.
LORA_MAIN = f"{ec._CFGS}/gemma4-26b-a4b-online-grpo-lora12.yaml"
MAY_DIFFER = {"use_peft", "lora_r", "lora_alpha", "lora_target_modules", "learning_rate", "gradient_accumulation_steps",
              "fsdp_reshard_after_forward", "use_grouped_gemm"}


def _stock_tree_check(pc, hub: str) -> str:
    """reject_unsyncable_model on a tiny Gemma 4 MoE with the EP layers the resolved config installs; a negative
    control first (the unwrapped stock tree must be refused), so a pass is not a dead check."""
    import torch
    from transformers import AutoConfig

    from halo.distributed.expert_parallel.parallelize import apply_ep_layers
    from halo.trainers.grpo.rollout.weight_push import reject_unsyncable_config, reject_unsyncable_model
    from tests.common.parallelism import single_process_ep_config
    from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

    reject_unsyncable_config(AutoConfig.from_pretrained(hub), "vllm")
    torch.manual_seed(0)
    stock = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"]).to(torch.bfloat16)
    try:
        reject_unsyncable_model(stock, "vllm")
    except ValueError as e:
        assert "no live EP layer" in str(e), e
    else:
        raise AssertionError("negative control: the unwrapped tiny Gemma 4 MoE was not refused")
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"]).to(torch.bfloat16)
    if pc.needs_ep_layers:  # the loader's own condition (_load_undistributed_model's wraps_experts)
        # The wrap is the same either way; grouped GEMM's kernel itself needs SM90+, so the CPU layer keeps the loop.
        apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=False))
    reject_unsyncable_model(model, "vllm")  # raises _reject_stock_tree's refusal when nothing wrapped
    return f"wraps EP layers={pc.needs_ep_layers}; negative control refused; resolved layout accepted"


def parse(arm: str, setting: str, hub: str, config: str | None = None) -> None:
    from trl import GRPOConfig

    from halo.configs.grpo_online import OnlineGRPOScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments, parallelism_config_from_args
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer

    plan = ec.SETTINGS[setting]
    cmd = ec.plan_entry_cmd(plan, "/tmp/gate-out")
    i = cmd.index("scripts/training/grpo/online.py") + 1
    argv = cmd[i:]
    if config:
        argv[0] = config
    assert cmd[cmd.index("torchrun") + 2] == f"--nproc_per_node={WORLD}", cmd
    parser = HaloArgumentParser((OnlineGRPOScriptArguments, GRPOConfig, ModelArguments, ParallelismArguments))
    import yaml

    undeclared = sorted(k for k in yaml.safe_load(open(argv[0])) if k not in parser._declared_field_names())
    assert not undeclared, f"keys this tree does not declare: {undeclared}"
    # use_cpu only here: TrainingArguments refuses bf16 on a host with no GPU. The launch never passes it.
    args, grpo, model, par = parser.parse_dict(parser.load_values([*argv, "--use_cpu=true"]))
    draft = {k: getattr(args, k) for k in vars(args) if k.startswith("rollout_draft_")}
    pc = parallelism_config_from_args(par, trainer_cls=DistributedOnlineGRPOTrainer, training_config=grpo,
                                      row_sources=(args,))
    lfw = bool(getattr(args, "loss_forward_importance_weights", False))
    tag = f"GATE {arm} [{os.getcwd()}]"
    print(f"{tag} HALO_ROLLOUT_DRAFT={os.environ.get('HALO_ROLLOUT_DRAFT')} argv: {shlex.join(argv)}")
    print(f"{tag} model={model.model_name_or_path}@{model.model_revision} use_peft={model.use_peft} "
          f"attn={model.attn_implementation} ep={pc.ep_size} etp={pc.expert_tp_size} tp={pc.tp_size} cp={pc.cp_size} "
          f"pp={pc.pp_size} grouped_gemm={pc.use_grouped_gemm} needs_ep_layers={pc.needs_ep_layers} "
          f"reshard_after_forward={pc.fsdp_reshard_after_forward} ep1_experts_fsdp={pc.experts_fsdp_managed}")
    rows = grpo.per_device_train_batch_size * grpo.gradient_accumulation_steps
    print(f"{tag} bs={grpo.per_device_train_batch_size} accum={grpo.gradient_accumulation_steps} world={WORLD} "
          f"completions/step={rows * WORLD} gens={grpo.num_generations} max_steps={grpo.max_steps} "
          f"lr={grpo.learning_rate} seed={grpo.seed} prompt={args.max_prompt_length} "
          f"completion={grpo.max_completion_length} is_corr={grpo.vllm_importance_sampling_correction} "
          f"beta={grpo.beta} gc={grpo.gradient_checkpointing}")
    print(f"{tag} draft={json.dumps(draft, default=str)} loss_forward_importance_weights={lfw}")
    assert model.use_peft is False and pc.ep_size == 1 and pc.use_grouped_gemm and pc.fsdp_reshard_after_forward
    assert (pc.tp_size, pc.cp_size, pc.pp_size, pc.expert_tp_size) == (1, 1, 1, 1)
    assert grpo.max_steps == plan["steps"] and abs(grpo.learning_rate - 1e-6) < 1e-12 and grpo.beta == 0.0
    assert (rows * WORLD) % WORLD == 0 and (rows * WORLD) % grpo.num_generations == 0 and rows % grpo.num_generations == 0
    if draft.get("rollout_draft_prefetch"):
        assert hasattr(DistributedOnlineGRPOTrainer, "_refuse_unservable_prefetch"), "no multi-rank prefetch here"
        assert not draft.get("rollout_draft_online"), "the MTP drafter is served frozen"
        DistributedOnlineGRPOTrainer._refuse_unservable_prefetch(
            types.SimpleNamespace(_prefetch=True, _skips_logprob_pass=lfw, parallelism_config=pc))
        print(f"{tag} multi-rank prefetch refusal: does not fire (prefetch on, world {WORLD}, "
              f"async_ratio={draft.get('rollout_draft_async_ratio')})")
    else:
        assert not os.environ.get("HALO_ROLLOUT_DRAFT"), "the plain arm runs with nothing added"
    print(f"{tag} stock tree: {_stock_tree_check(pc, hub)}")
    request = args.build_draft_request() if hasattr(args, "build_draft_request") else None
    if request is not None:
        from transformers import AutoConfig

        from halo.models.draft.engine_config import reject_unservable_draft

        reject_unservable_draft(request, AutoConfig.from_pretrained(hub))
        print(f"{tag} draft request accepted for the 26B-A4B config: {request}")
    print(f"GATE {arm} PASS")


def plan(hub: str) -> None:
    import yaml

    head = ec.WORKSPACE
    for name in SETTINGS:
        st = ec.SETTINGS[name]
        cfg = yaml.safe_load(open(f"{head}/{st['entry_config']}"))
        lora = yaml.safe_load(open(f"{head}/{LORA_MAIN}"))
        changed = sorted(k for k in set(cfg) | set(lora) if cfg.get(k) != lora.get(k))
        assert set(changed) <= MAY_DIFFER, f"{name}: the full config moves more than the LoRA main's PEFT/lr/batch: {changed}"
        world = ec.trainer_gpus(st)
        per_step = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] * world
        assert world == WORLD and per_step % 3 == 0 and per_step % cfg["num_generations"] == 0, (world, per_step)
        print(f"=== {name}: sequence {ec.setting_sequence(st)} cap {st['cap_min']} min (HF {st.get('hf_cap_min')}) "
              f"est {ec.est_minutes(st):.1f} min, trainer GPUs {ec.trainer_devices(st)}, {per_step} completions/step; "
              f"vs the LoRA main: {changed}")
        for arm in st["arms"]:
            sp = st["arm_specs"][arm]
            tree, env = ec.entry_tree(arm, specs=st["arm_specs"])
            srv_arm, srv_head = ("plain", st["head"]) if not sp["server"] else (arm, sp["server"])
            server = ec.server_cmd(srv_arm, srv_head, head, st["server_max_len"], **ec.plan_server(st),
                                   spec_extra=sp.get("spec_extra"))
            trainer = ec.plan_entry_cmd(st, "/cache/g2_poc/<stamp>/run")
            assert server[3] == "google/gemma-4-26B-A4B-it" and "--moe-backend" in server and "--chat-template" in server
            assert ("--speculative-config" in server) == bool(sp["server"])
            if sp["server"]:
                spec = json.loads(server[server.index("--speculative-config") + 1])
                assert spec["method"] == "mtp" and spec["model"] == "google/gemma-4-26B-A4B-it-assistant", spec
            if env.get("HALO_ROLLOUT_DRAFT"):
                d = yaml.safe_load(open(f"{head}/{env['HALO_ROLLOUT_DRAFT']}"))
                assert d.get("rollout_draft_prefetch") is True and not d.get("rollout_draft_online"), d
                if sp["server"]:
                    assert d["rollout_draft_tokens"] == spec["num_speculative_tokens"], (d, spec)
            assert sp["tree"] == "head" or not env, (arm, env)  # the base tree runs with nothing added
            assert "--nproc_per_node=3" in trainer
            print(f"[{arm}] server:  {shlex.join(server)}")
            print(f"[{arm}] trainer: (cd {tree}) CUDA_VISIBLE_DEVICES={ec.trainer_devices(st)} "
                  f"{' '.join(f'{k}={v}' for k, v in env.items())} {shlex.join(trainer)}")
        if name.endswith("smoke"):
            assert st["arm_specs"][st["sequence"][0][0]].get("env", {}).get("HALO_MEM_LOG") == "1"
    print("GATE plan PASS")


if __name__ == "__main__":
    {"parse": lambda: parse(*sys.argv[2:6]), "plan": lambda: plan(sys.argv[2])}[sys.argv[1]]()
