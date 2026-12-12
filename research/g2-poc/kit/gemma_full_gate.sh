#!/bin/bash
# CPU gate for the gemma_full* settings in local Docker (no GPU, 8 GiB, 4 cores): every arm's launch line through its
# own tree's parser (mtp_async: the head tree; plain: the base commit's tree, untouched), the base's keys, the multi-rank
# prefetch and stock-tree refusals for the resolved args, batch % 3, and the server + trainer commands.
#   bash gemma_full_gate.sh <head tree> <base tree> [setting|all]      prints GEMMA_FULL_GATE_OK on success
set -u
HEAD_TREE=$(cd "${1:?head tree}" && pwd)
BASE_TREE=$(cd "${2:?base tree (git archive db5cca3f)}" && pwd)
WHICH=${3:-all}
IMG=public.ecr.aws/whitecircle/halo:hopper-1.3.0
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
KIT=/head/research/g2-poc/kit
[ -f "$BASE_TREE/scripts/training/grpo/online.py" ] || { echo "no base tree at $BASE_TREE"; exit 1; }
# The release's own config.json (public file, pinned revision) for the sync gate and the draft request.
HUB=$(mktemp -d /var/tmp/powerhouse/gemma-gate-hub-XXXXXX)
timeout 120 curl -sfL -o "$HUB/config.json" "https://huggingface.co/google/gemma-4-26B-A4B-it/resolve/$REV/config.json" \
  || { echo "config.json fetch failed"; exit 1; }
LOG=$(mktemp /var/tmp/powerhouse/gemma-gate-XXXXXX.log)
run() {  # run <tree mount> <env...> -- <cmd...>: one bounded CPU container, the tree as cwd and PYTHONPATH
  local tree=$1; shift
  local envs=()
  while [ "$1" != -- ]; do envs+=(-e "$1"); shift; done; shift
  timeout 900 docker run --rm --memory 8g --cpus 4 -v "$HEAD_TREE:/head:ro" -v "$BASE_TREE:/base:ro" -v "$HUB:/hub:ro" \
    -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e G2_TARGET=gemma -e G2_WORKSPACE=/head \
    -e G2_BASE=/base -e G2_KIT=$KIT -e PYTHONPATH=$tree "${envs[@]}" -w $tree $IMG "$@" </dev/null
}
fail=0
step() { echo "--- $*" | tee -a "$LOG"; }
step "plan (head tree)"
run /head -- python3 $KIT/gemma_full_gate.py plan /hub 2>&1 | grep -v Warning | tee -a "$LOG" | tail -40
grep -q "GATE plan PASS" "$LOG" || fail=1
settings=$(cd "$HEAD_TREE/research/g2-poc/kit" && G2_TARGET=gemma python3 -c "
import e2e_common as ec; print(' '.join(n for n in ec.SETTINGS if n.startswith('gemma_full')))")
[ "$WHICH" = all ] || settings=$WHICH
for s in $settings; do
  for arm in $(cd "$HEAD_TREE/research/g2-poc/kit" && G2_TARGET=gemma python3 -c "
import e2e_common as ec; print(' '.join(ec.SETTINGS['$s']['arms']))"); do
    spec=$(cd "$HEAD_TREE/research/g2-poc/kit" && G2_TARGET=gemma python3 -c "
import e2e_common as ec; sp = ec.SETTINGS['$s']['arm_specs']['$arm']
env = {**({'HALO_ROLLOUT_DRAFT': sp['draft']} if sp['draft'] else {}), **sp.get('env', {})}
print(sp['tree'], ' '.join(f'{k}={v}' for k, v in env.items()))")
    tree=${spec%% *}; envs=${spec#* }; [ "$envs" = "$tree" ] && envs=
    n=$(grep -c "GATE $arm PASS" "$LOG")
    if [ "$tree" = base ]; then
      step "parse $s/$arm on the BASE tree (db5cca3f, untouched; reads the head's config file)"
      cfg=$(cd "$HEAD_TREE/research/g2-poc/kit" && G2_TARGET=gemma python3 -c "import e2e_common as ec; print(ec.SETTINGS['$s']['entry_config'])")
      run /base $envs -- python3 $KIT/gemma_full_gate.py parse "$arm" "$s" /hub "/head/$cfg" 2>&1 | grep "GATE\|Error\|error\|assert" | tee -a "$LOG"
    else
      step "parse $s/$arm on the HEAD tree ($envs)"
      run /head $envs -- python3 $KIT/gemma_full_gate.py parse "$arm" "$s" /hub 2>&1 | grep "GATE\|Error\|error\|assert" | tee -a "$LOG"
    fi
    [ "$(grep -c "GATE $arm PASS" "$LOG")" -gt "$n" ] || { echo "FAILED: $s/$arm"; fail=1; }
  done
done
step "the base commit's parser declares every key of the entry config (as hf_jobs.sh's base-key gate)"
run /base -- python3 -c "
import yaml
from trl import GRPOConfig
from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.parser import HaloArgumentParser
cfg = '/head/scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-grpo-full12.yaml'
p = HaloArgumentParser((OnlineGRPOScriptArguments, GRPOConfig, ModelArguments, ParallelismArguments))
bad = [k for k in yaml.safe_load(open(cfg)) if k not in p._declared_field_names()]
assert not bad, bad
v = p.load_values([cfg]); v.update(output_dir='/tmp/o', use_cpu=True); p.parse_dict(v)
print('BASE_KEYS_OK')" 2>&1 | grep "BASE_KEYS_OK\|Error" | tee -a "$LOG"
grep -q BASE_KEYS_OK "$LOG" || fail=1
/bin/rm -r "$HUB"
[ "$fail" = 0 ] && echo "GEMMA_FULL_GATE_OK (log $LOG)" || echo "GEMMA_FULL_GATE_FAILED (log $LOG)"
