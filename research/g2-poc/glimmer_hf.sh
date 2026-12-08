#!/bin/bash
# opt-meta (Muse Glimmer 30B) on HF Jobs h200x2 ($10/h): stage this checkout (head) + the base commit's tree, CPU gates in local Docker,
# submit one job with a hard timeout. Worst case = timeout x $10/h.
#   bash research/g2-poc/glimmer_hf.sh smoke|headline|ablation      DRY=1 stops before submitting
set -u
STAGE_NAME=${1:?smoke|headline|ablation}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HF=/var/tmp/powerhouse/magi-venv/bin/hf
BASE_COMMIT=db5cca3f2f529557a50dc9c76d116469dfbbdb32
IMG=public.ecr.aws/whitecircle/halo:hopper-1.3.0
case $STAGE_NAME in
  smoke) SETTING=glimmer_smoke; CAP=${CAP:-30} ;;
  headline) SETTING=glimmer_headline; CAP=${CAP:-55} ;;
  ablation) SETTING=glimmer_ablation; CAP=${CAP:-55} ;;
  headline2) SETTING=glimmer_headline2; CAP=${CAP:-59} ;;
  sync) SETTING=glimmer_sync; CAP=${CAP:-59} ;;
  *) echo "unknown stage"; exit 1 ;;
esac
[ "$CAP" -le 59 ] || { echo "cap over 59 min (\$10 at h200x2)"; exit 1; }
git -C "$ROOT" diff --quiet HEAD -- . || { echo "uncommitted changes: commit first"; exit 1; }
git -C "$ROOT" merge-base --is-ancestor cc9490af HEAD || { echo "prefetch fix (cc9490af) not merged"; exit 1; }
if [ "$STAGE_NAME" != smoke ]; then
  [ -f /var/tmp/powerhouse/tree-data/AUDIT_BROKEN ] && { echo "AUDIT_BROKEN: not launching"; exit 1; }
  [ -f /var/tmp/powerhouse/tree-data/AUDIT_OK ] || { echo "no AUDIT_OK yet: not launching a paid headline/ablation"; exit 1; }
fi
ST=$(mktemp -d /var/tmp/powerhouse/tree-data/glimmer-stage-XXXXXX)
mkdir -p "$ST/tree/head" "$ST/tree/base" "$ST/up"
(cd "$ROOT" && git ls-files -z | grep -zv '^research/g2-poc/results/' | tar --null --no-recursion -T - -cf - | tar -x -C "$ST/tree/head") || { echo "stage failed"; exit 1; }
git -C "$ROOT" archive $BASE_COMMIT | tar -x -C "$ST/tree/base" || { echo "base stage failed"; exit 1; }
# /repo in the job is a bucket mount: one tarball per tree
tar -czf "$ST/up/head.tgz" -C "$ST/tree/head" . && tar -czf "$ST/up/base.tgz" -C "$ST/tree/base" . || { echo "tar failed"; exit 1; }
echo "staged $(git -C "$ROOT" rev-parse --short HEAD) (head) and ${BASE_COMMIT:0:8} (base) at $ST: $(du -sh "$ST/up" | cut -f1) uploaded"
# gate: the harness plan and every arm's server command, in the image on CPU
G=$(mktemp)
timeout 900 docker run --rm --memory 8g --cpus 4 -v "$ST/tree/head:/tree:ro" -e G2_TARGET=glimmer -e G2_WORKSPACE=/tree \
  -e G2_KIT=/tree/research/g2-poc/kit -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -w /tree $IMG \
  python3 -c "
import sys; sys.path.insert(0, '/tree/research/g2-poc/kit'); import e2e_common as ec, ast
ast.parse(open('/tree/research/g2-poc/hfjob_run.py').read())
st = ec.SETTINGS['$SETTING']; print('GATE_OK', ec.setting_sequence(st), ec.timeout_s(st) // 60)
for a, sp in st['arm_specs'].items(): ec.server_cmd('plain' if not sp['server'] else a, sp['server'] or st['head'])
" </dev/null 2>&1 | tail -3 | tee "$G"
grep -q GATE_OK "$G" || { echo "gate FAILED: not submitting"; exit 1; }
echo "PLAN: $SETTING on h200x2, image $IMG, hard timeout ${CAP}m -> worst case \$$(( CAP * 10 / 60 )).$(( (CAP * 10 % 60) * 10 / 60 ))"
[ "${DRY:-0}" = 1 ] && { echo "DRY=1: gates passed, not submitted"; exit 0; }
# Our own runs only: G2_CACHE_BUCKET=<user>/<bucket> mounts a read-write HF bucket as the vLLM/Triton compile cache, so a
# repeat job skips torch.compile (the judges' rerun is cold). Unset: a cold cache in /tmp, as before.
CACHE_ARGS=()
[ -n "${G2_CACHE_BUCKET:-}" ] && CACHE_ARGS=(-v "hf://buckets/$G2_CACHE_BUCKET:/pcache" -e G2_CACHE_ROOT=/pcache/vllm-cache)
out=$($HF jobs run --detach --flavor h200x2 --timeout ${CAP}m --name glimmer-$STAGE_NAME -v "$ST/up:/repo:ro" "${CACHE_ARGS[@]}" $IMG \
  bash -c "mkdir -p /work/head && tar -xzf /repo/head.tgz -C /work/head && python3 -u /work/head/research/g2-poc/hfjob_run.py $SETTING $CAP" 2>&1 | grep -viE 'token|secret' | tail -5)
id=$(echo "$out" | grep -oE '[0-9a-f]{24}' | head -1)
[ -n "$id" ] || { echo "submit failed: $out"; exit 1; }
mkdir -p "$ROOT/research/g2-poc/results/glimmer-$STAGE_NAME"
echo "$id" > "$ROOT/research/g2-poc/results/glimmer-$STAGE_NAME/jobid"
echo "submitted: $id"
