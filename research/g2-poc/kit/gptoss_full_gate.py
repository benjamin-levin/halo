"""CPU gate for the gptoss_full* settings (official gpt-oss-20b-online-grpo-ep2 row, Modal H200:3), run in the Halo
image with cwd = PYTHONPATH = the tree an arm runs (no GPU):

    python3 gptoss_full_gate.py parse <arm> [setting]   # one arm's trainer argv through that tree's own parser
    python3 gptoss_full_gate.py plan                 # (head tree) every gptoss_full setting's launch lines + file checks

`parse` reads the launch line the kit builds (e2e_common.plan_entry_cmd) and HALO_ROLLOUT_DRAFT from the environment,
exactly as torchrun's ranks would, and prints what the run trains: model, EP / TP / CP sizes, attention, PEFT, the
draft keys, and whether rollout_draft_prefetch's multi-rank refusal would fire."""

import json
import os
import shlex
import sys

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
import e2e_common as ec  # noqa: E402

SETTINGS = [n for n in ec.SETTINGS if n.startswith("gptoss_full")]


def parse(arm: str, setting: str = "gptoss_fullsmoke") -> None:
    from trl import GRPOConfig

    from halo.configs.grpo_online import OnlineGRPOScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments

    plan = ec.SETTINGS[setting]
    cmd = ec.plan_entry_cmd(plan, "/tmp/gate-out")
    argv = cmd[cmd.index("scripts/training/grpo/online.py") + 1:]
    parser = HaloArgumentParser((OnlineGRPOScriptArguments, GRPOConfig, ModelArguments, ParallelismArguments))
    # use_cpu only here: TrainingArguments refuses bf16 on a host with no GPU. The launch never passes it.
    args, grpo, model, par = parser.parse_dict(parser.load_values([*argv, "--use_cpu=true"]))
    draft = {k: getattr(args, k) for k in vars(args) if k.startswith("rollout_draft_")}
    lfw = bool(getattr(args, "loss_forward_importance_weights", False))
    sizes = {k: getattr(par, k, None) for k in ("expert_parallel_size", "tensor_parallel_size",
                                                 "expert_tensor_parallel_size", "context_parallel_size",
                                                 "pipeline_parallel_size")}
    refused = draft.get("rollout_draft_prefetch") and (
        lfw or any((sizes[k] or 1) > 1 for k in ("tensor_parallel_size", "expert_tensor_parallel_size",
                                                 "context_parallel_size")))
    print(f"GATE {arm} setting={setting} tree={os.getcwd()} HALO_ROLLOUT_DRAFT={os.environ.get('HALO_ROLLOUT_DRAFT')}")
    print(f"GATE {arm} argv: {shlex.join(argv)}")
    print(f"GATE {arm} model={model.model_name_or_path}@{model.model_revision} use_peft={model.use_peft} "
          f"attn={model.attn_implementation} reset_sinks={getattr(model, 'reset_sinks', None)} sizes={sizes}")
    print(f"GATE {arm} bs={grpo.per_device_train_batch_size} accum={grpo.gradient_accumulation_steps} "
          f"gens={grpo.num_generations} max_steps={grpo.max_steps} lr={grpo.learning_rate} seed={grpo.seed} "
          f"completion={grpo.max_completion_length} is_corr={grpo.vllm_importance_sampling_correction} "
          f"timeout={grpo.vllm_server_timeout} gc={grpo.gradient_checkpointing}")
    print(f"GATE {arm} draft={json.dumps(draft, default=str)}")
    print(f"GATE {arm} loss_forward_importance_weights={lfw} prefetch_refused={bool(refused)}")
    request = args.build_draft_request() if hasattr(args, "build_draft_request") else None
    if request is not None:
        from transformers import AutoConfig

        from halo.models.draft.engine_config import reject_unservable_draft

        cfg = AutoConfig.from_pretrained(model.model_name_or_path, revision=model.model_revision)
        reject_unservable_draft(request, cfg)
        print(f"GATE {arm} draft request accepted for {cfg.model_type}: {request}")
    assert model.use_peft is False and sizes["expert_parallel_size"] == 2 and grpo.max_steps == plan["steps"]
    assert model.attn_implementation == "flex_attention" and not refused
    print(f"GATE {arm} PASS")


def plan() -> None:
    head, base = ec.WORKSPACE, ec.BASE
    for name in SETTINGS:
        st = ec.SETTINGS[name]
        print(f"=== {name}: sequence {ec.setting_sequence(st)} cap {st['cap_min']} min est {ec.est_minutes(st):.1f} min "
              f"trainer GPUs {ec.trainer_devices(st)}")
        for arm in st["arms"]:
            sp = st["arm_specs"][arm]
            tree, env = ec.entry_tree(arm, specs=st["arm_specs"])
            srv_arm, srv_head = ("plain", st["head"]) if not sp["server"] else (arm, sp["server"])
            server = ec.server_cmd(srv_arm, srv_head, head, st["server_max_len"], **ec.plan_server(st))
            trainer = ec.plan_entry_cmd(st, "/cache/g2_poc/<stamp>/run")
            assert os.path.isfile(f"{tree}/{st['entry_config']}"), (tree, st["entry_config"])
            if env.get("HALO_ROLLOUT_DRAFT"):
                assert os.path.isfile(f"{tree}/{env['HALO_ROLLOUT_DRAFT']}"), env
            assert ("--speculative-config" in server) == bool(sp["server"])
            assert sp["tree"] == "head" or not env, (arm, env)  # the base tree runs with nothing added
            if env.get("HALO_SHAPE_WARMUP"):
                assert os.path.isfile(f"{tree}/halo/trainers/grpo/shape_warmup.py")
            assert "--nproc_per_node=2" in trainer and "--attn_implementation=flex_attention" in trainer
            print(f"[{arm}] server:  {shlex.join(server)}")
            print(f"[{arm}] trainer: (cd {tree}) CUDA_VISIBLE_DEVICES={ec.trainer_devices(st)} "
                  f"{' '.join(f'{k}={v}' for k, v in env.items())} {shlex.join(trainer)}")
    same = open(f"{head}/{ec.GPTOSS_FULL_CONFIG}").read() == open(f"{base}/{ec.GPTOSS_FULL_CONFIG}").read()
    print(f"GATE official config identical on base and head: {same}")
    assert same
    print("GATE plan PASS")


if __name__ == "__main__":
    {"parse": lambda: parse(*sys.argv[2:4]), "plan": plan}[sys.argv[1]]()
