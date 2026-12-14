#!/bin/bash
# The HF Jobs targets (opt-gpt-oss, opt-meta, opt-gemma, opt-mistral full) on h200x2 ($10/h; opt-gemma full on h200x4,
# $20/h): stage this checkout (head) + the base commit's tree, CPU gates in local Docker, submit one job with a hard
# timeout. Worst case = timeout x the flavor's rate, printed; over $10 it needs OVER10=1 (Ben's OK).
#   bash research/g2-poc/hf_jobs.sh <target> <stage>      DRY=1 stops before submitting
#   gptoss:  smoke | headline | ablation
#   glimmer: smoke | headline | ablation | headline2 | sync
#   gemma:   smoke | headline | sync | delta | adaptive | auto | fullsmoke | fullheadline | fullauto | fullratio   (full*: h200x4)
#   ministral: fullsmoke | fullheadline | fullsync | fullratio   (the full fine-tune; its LoRA settings run on Modal)
# The setting is <target>_<stage> in kit/e2e_common.py; the track's config files must be in this checkout.
set -u
TARGET=${1:?gptoss|glimmer|gemma|ministral}
STAGE_NAME=${2:?stage}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HF=/var/tmp/powerhouse/magi-venv/bin/hf
BASE_COMMIT=db5cca3f2f529557a50dc9c76d116469dfbbdb32
IMG=${G2_IMG:-cr.hf.co/whitecircle/halo:hopper-1.3.0}  # same digest as public.ecr.aws/whitecircle/halo:hopper-1.3.0 (sha256:aaeab65b); the HF mirror avoids ECR 429s
SETTING=${TARGET}_${STAGE_NAME}
MAXCAP=55
FLAVOR=h200x2  # the flavor and its $/h (HF Jobs list price, research FULL_FT_PLAN.md section 3)
RATE=10
AUDIT=1  # gptoss and glimmer: a paid headline/ablation waits for the audit marker, as before
case $TARGET/$STAGE_NAME in
  gptoss/smoke) DEF=25 ;;
  gptoss/headline|gptoss/ablation) DEF=55 ;;
  glimmer/smoke) DEF=30 ;;
  glimmer/headline|glimmer/ablation) DEF=55 ;;
  glimmer/headline2|glimmer/sync) DEF=59; MAXCAP=59 ;;
  glimmer/fullsmoke) DEF=20; FLAVOR=h200x8; RATE=40 ;;
  glimmer/fullheadline) DEF=60; FLAVOR=h200x8; RATE=40 ;;
  glimmer/fullauto) DEF=30; FLAVOR=h200x8; RATE=40 ;;
  glimmer/fullA) DEF=30; FLAVOR=h200x8; RATE=40 ;;
  glimmer/fullA_base) DEF=17; FLAVOR=h200x8; RATE=40 ;;
  glimmer/fullB) DEF=35; FLAVOR=h200x8; RATE=40 ;;
  glimmer/fullB_base|glimmer/fullB_head) DEF=24; FLAVOR=h200x8; RATE=40 ;;  # gates only: these run on Modal (glimmer_modal.py)
  gemma/smoke) DEF=30; AUDIT=0 ;;
  gemma/headline|gemma/sync) DEF=55; AUDIT=0 ;;
  gemma/delta) DEF=14; AUDIT=0 ;;
  gemma/adaptive|gemma/auto) DEF=45; AUDIT=0 ;;
  gemma/fullsmoke) DEF=21; AUDIT=0; FLAVOR=h200x4; RATE=20 ;;
  gemma/fullheadline) DEF=55; AUDIT=0; FLAVOR=h200x4; RATE=20 ;;
  gemma/fullauto) DEF=40; AUDIT=0; FLAVOR=h200x4; RATE=20 ;;
  gemma/fullratio) DEF=40; AUDIT=0; FLAVOR=h200x4; RATE=20 ;;
  ministral/fullsmoke) DEF=15; AUDIT=0 ;;
  ministral/fullheadline|ministral/fullsync|ministral/fullratio) DEF=55; AUDIT=0 ;;
  *) echo "unknown target/stage: $TARGET/$STAGE_NAME"; exit 1 ;;
esac
[ "$TARGET" = glimmer ] && [ "$RATE" = 10 ] && MAXCAP=59
CAP=${CAP:-$DEF}
WORST=$(awk -v c="$CAP" -v r="$RATE" 'BEGIN { printf "%.2f", c * r / 60 }')
echo "COST: $SETTING on $FLAVOR at \$$RATE/h, hard timeout ${CAP}m -> worst case \$$WORST"
[ "$CAP" -le 60 ] || { echo "cap over 60 min: refused"; exit 1; }
if [ "$RATE" != 10 ]; then  # h200x2's table keeps every cap at or under $10 (glimmer's 59 min: $9.83)
  MAXCAP=$(( 600 / RATE ))
  [ "$CAP" -le "$MAXCAP" ] || [ "${OVER10:-0}" = 1 ] || {
    echo "worst case \$$WORST is over \$10 (cap ${CAP}m > ${MAXCAP}m on $FLAVOR): set OVER10=1 only with Ben's OK"; exit 1; }
  MAXCAP=60
fi
[ "$CAP" -le "$MAXCAP" ] || { echo "cap over $MAXCAP min (\$10 at h200x2)"; exit 1; }
git -C "$ROOT" diff --quiet HEAD -- . || { echo "uncommitted changes: commit first"; exit 1; }
git -C "$ROOT" merge-base --is-ancestor cc9490af HEAD || { echo "prefetch fix (cc9490af) not merged"; exit 1; }
if [ "$AUDIT" = 1 ] && [ "$STAGE_NAME" != smoke ]; then
  [ -f /var/tmp/powerhouse/tree-data/AUDIT_BROKEN ] && { echo "AUDIT_BROKEN: not launching"; exit 1; }
  [ -f /var/tmp/powerhouse/tree-data/AUDIT_OK ] || { echo "no AUDIT_OK yet: not launching a paid headline/ablation"; exit 1; }
fi
ST=$(mktemp -d /var/tmp/powerhouse/tree-data/$TARGET-stage-XXXXXX)
mkdir -p "$ST/tree/head" "$ST/tree/base" "$ST/up"
(cd "$ROOT" && git ls-files -z | grep -zv '^research/g2-poc/results/' | tar --null --no-recursion -T - -cf - | tar -x -C "$ST/tree/head") || { echo "stage failed"; exit 1; }
git -C "$ROOT" archive $BASE_COMMIT | tar -x -C "$ST/tree/base" || { echo "base stage failed"; exit 1; }
# /repo in the job is a bucket mount: one tarball per tree
tar -czf "$ST/up/head.tgz" -C "$ST/tree/head" . && tar -czf "$ST/up/base.tgz" -C "$ST/tree/base" . || { echo "tar failed"; exit 1; }
echo "staged $(git -C "$ROOT" rev-parse --short HEAD) (head) and ${BASE_COMMIT:0:8} (base) at $ST: $(du -sh "$ST/up" | cut -f1) uploaded"
# gate: the harness plan and every arm's server command, in the image on CPU
G=$(mktemp)
timeout 900 docker run --rm --memory 8g --cpus 4 -v "$ST/tree/head:/tree:ro" -e G2_TARGET=$TARGET -e G2_WORKSPACE=/tree \
  -e G2_KIT=/tree/research/g2-poc/kit -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -w /tree $IMG \
  python3 -c "
import os, sys; sys.path.insert(0, '/tree/research/g2-poc/kit'); import e2e_common as ec, ast
ast.parse(open('/tree/research/g2-poc/hfjob_run.py').read())
st = ec.SETTINGS['$SETTING']
assert os.path.exists('/tree/' + st['entry_config']), st['entry_config']
for a, sp in st['arm_specs'].items():
    cmd = ec.server_cmd('plain' if not sp['server'] else a, sp['server'] or st['head'], max_len=st.get('server_max_len', 2048),
                        **ec.plan_server(st, sp), spec_extra=sp.get('spec_extra'))
    assert cmd[3] == st.get('model', ec.MODEL), cmd[:4]
    assert not sp['draft'] or os.path.exists('/tree/' + sp['draft']), sp['draft']
print('GATE_OK', ec.setting_sequence(st), ec.timeout_s(st) // 60)
" </dev/null 2>&1 | tail -3 | tee "$G"
grep -q GATE_OK "$G" || { echo "gate FAILED: not submitting"; exit 1; }
# gate: the base commit declares every key of the entry config (the base arms run the same file; Halo refuses a key no
# config declares), parsed by the base tree's own parser
timeout 900 docker run --rm --memory 8g --cpus 4 -v "$ST/tree/base:/tree:ro" -v "$ST/tree/head:/head:ro" -e PYTHONPATH=/tree \
  -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -w /tree $IMG python3 -c "
import sys, yaml; sys.path.insert(0, '/head/research/g2-poc/kit'); import e2e_common as ec
from trl import GRPOConfig
from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.parser import HaloArgumentParser
cfg = '/head/' + ec.SETTINGS['$SETTING']['entry_config']
p = HaloArgumentParser((OnlineGRPOScriptArguments, GRPOConfig, ModelArguments, ParallelismArguments))
bad = [k for k in yaml.safe_load(open(cfg)) if k not in p._declared_field_names()]
assert not bad, f'keys the base commit does not declare: {bad}'
v = p.load_values([cfg]); v.update(output_dir='/tmp/o', use_cpu=True)  # use_cpu: this CPU gate only
p.parse_dict(v)
print('BASE_KEYS_OK', cfg.rsplit('/', 1)[1])
" </dev/null 2>&1 | tail -2 | tee "$G"
grep -q BASE_KEYS_OK "$G" || { echo "base-key gate FAILED: not submitting"; exit 1; }
# gate (opt-gemma full): every arm's launch line through its own tree's parser, the base's keys, the sync and prefetch
# refusals for the resolved args, batch % 3, and the server + trainer commands (kit/gemma_full_gate.sh)
case $TARGET/$STAGE_NAME in gemma/full*)
  timeout 1500 bash "$ROOT/research/g2-poc/kit/gemma_full_gate.sh" "$ST/tree/head" "$ST/tree/base" "$SETTING" </dev/null 2>&1 | tail -4 | tee "$G"
  grep -q GEMMA_FULL_GATE_OK "$G" || { echo "gemma full gate FAILED: not submitting"; exit 1; } ;;
esac
echo "PLAN: $SETTING on $FLAVOR, image $IMG, hard timeout ${CAP}m -> worst case \$$WORST"
[ "${DRY:-0}" = 1 ] && { echo "DRY=1: gates passed, not submitted"; exit 0; }
# Our own runs only: G2_CACHE_BUCKET=<user>/<bucket> mounts a read-write HF bucket as the vLLM/Triton compile cache, so a
# repeat job skips torch.compile (the judges' rerun is cold). Unset: a cold cache in /tmp, as before.
CACHE_ARGS=()
[ -n "${G2_CACHE_BUCKET:-}" ] && CACHE_ARGS=(-v "hf://buckets/$G2_CACHE_BUCKET:/pcache" -e G2_CACHE_ROOT=/pcache/vllm-cache)
out=$($HF jobs run --detach --flavor $FLAVOR --timeout ${CAP}m --name $TARGET-$STAGE_NAME -v "$ST/up:/repo:ro" "${CACHE_ARGS[@]}" $IMG \
  bash -c "mkdir -p /work/head && tar -xzf /repo/head.tgz -C /work/head && python3 -u /work/head/research/g2-poc/hfjob_run.py $SETTING $CAP" 2>&1 | grep -viE 'token|secret' | tail -5)
id=$(echo "$out" | grep -oE '[0-9a-f]{24}' | head -1)
[ -n "$id" ] || { echo "submit failed: $out"; exit 1; }
mkdir -p "$ROOT/research/g2-poc/results/$TARGET-$STAGE_NAME"
echo "$id" > "$ROOT/research/g2-poc/results/$TARGET-$STAGE_NAME/jobid"
echo "submitted: $id"
