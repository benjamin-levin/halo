#!/bin/bash
# The CPU-only probe on this machine, in Docker, at no cost: the same checks the Modal probe runs (e2e_common.py
# probe), in the same Halo image, with the vLLM 0.32.0 venv built once into a persistent directory on /home.
# Host limits: one container at a time, each --memory 8g --cpus 4 and at most 1800 s, no GPUs.
#   bash local_probe.sh [head] [draft_lr]      -> writes ../g2_poc_probe_local.log
set -euo pipefail
HEAD="${1:-taobao}"; LR="${2:-1e-5}"
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POC="$(dirname "$KIT")"
FAST="${FAST:-$HOME/fast}"   # fastmodal.py / fastmodal_multi.py (Modal ships them to /root)
CORE="$(cd "$POC/../.." && pwd)"   # this checkout (branch g2-poc)
IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
SCRATCH="${ONLINE_E2E_SCRATCH:-/home/powerhouse/docker-scratch/online_e2e}"   # /home: / has too little room
LOG="$POC/g2_poc_probe_local.log"
mkdir -p "$SCRATCH"/{vllm-venv,nccl_compat,uv-cache,hf,home,tmp}

# Disk guard: the venv and uv cache go to $SCRATCH; refuse if that filesystem would drop under 20 GB free.
need_gb=20; venv_gb=$([ -f "$SCRATCH/vllm-venv/.online_e2e_built" ] && echo 0 || echo 16)
free_gb=$(df -BG --output=avail "$SCRATCH" | tail -1 | tr -dc 0-9)
if [ $((free_gb - venv_gb)) -lt $need_gb ]; then
  echo "refusing: $SCRATCH has ${free_gb} GB free, the venv needs ~${venv_gb} GB, floor ${need_gb} GB" >&2; exit 2
fi
root_free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
[ "$root_free" -ge 22 ] || { echo "refusing: / has ${root_free} GB free (< 22 GB)" >&2; exit 2; }

docker image inspect "$IMAGE" >/dev/null || { echo "image $IMAGE is not pulled" >&2; exit 2; }

mounts=(
  -v "$SCRATCH/vllm-venv:/opt/vllm-venv" -v "$SCRATCH/nccl_compat:/opt/nccl_compat"
  -v "$SCRATCH/uv-cache:/scratch/uv-cache" -v "$SCRATCH/hf:/cache/hf" -v "$SCRATCH/home:/scratch/home"
  -v "$SCRATCH/tmp:/scratch/tmp"
  -v "$KIT/vllm_env.sh:/opt/halo/vllm_env.sh:ro" -v "$KIT:/opt/online_e2e:ro" -v "$CORE:/workspace:ro"
  -v "$CORE/docker/engine_source_patch.py:/opt/halo/engine_source_patch.py:ro"
  -v "$CORE/docker/nccl_pin.py:/opt/halo/nccl_pin.py:ro" -v "$CORE/uv.lock:/opt/halo/uv.lock:ro"
  -v "$CORE/docker/vllm/patches/patch_vllm_source.py:/opt/halo/patch_vllm_source.py:ro"
  -v "$CORE/docker/vllm/verify_image.py:/opt/halo/verify_image.py:ro"
  -v "$CORE/docker/vllm/patches/verify_topp_split_guard.py:/opt/halo/verify_topp_split_guard.py:ro"
  -v "$CORE/docker/vllm/parity:/opt/halo/parity:ro"
)
for f in sitecustomize.py vllm_layerwise_reload_patch.py vllm_weight_transfer_reinit_patch.py \
         vllm_reasoning_forced_end_patch.py vllm_thinking_budget_completion_patch.py \
         vllm_image_identity_patch.py vllm_topp_split_guard_patch.py; do
  mounts+=(-v "$CORE/docker/vllm/patches/$f:/opt/vllm_patches/$f:ro")
done
envs=(-e HOME=/scratch/home -e USER=probe -e LOGNAME=probe -e TMPDIR=/scratch/tmp -e UV_CACHE_DIR=/scratch/uv-cache
      -e HF_HOME=/cache/hf -e HF_HUB_DISABLE_TELEMETRY=1 -e CUDA_VISIBLE_DEVICES=)

run() {  # one bounded container; the name lets a timeout remove it, not only the CLI
  local name="online-e2e-probe-$$-$1"; shift
  local rc=0
  # RUN_USER=root only for the driver check: Modal runs as root and puts the driver in /root, which is 0700.
  timeout 1800 docker run --rm --name "$name" --memory 8g --cpus 4 --user "${RUN_USER:-$(id -u):$(id -g)}" \
    "${mounts[@]}" "${envs[@]}" -w /workspace "$IMAGE" "$@" </dev/null || rc=$?
  docker rm -f "$name" >/dev/null 2>&1 || true
  return $rc
}

t0=$(date +%s)
echo "[local] setup venv in $SCRATCH (once)"
run setup python3 /opt/online_e2e/e2e_common.py setup-venv
echo "[local] probe (head=$HEAD lr=$LR)"
run probe python3 /opt/online_e2e/e2e_common.py probe "$HEAD" "$LR" > "$LOG"
echo "[local] driver import at its container path (/root/g2_poc.py, Modal stubbed)"
drv=(-v "$POC/g2_poc.py:/root/g2_poc.py:ro" -v "$POC/probe_stub:/opt/modal_stub:ro"
     -v "$FAST/fastmodal.py:/root/fastmodal.py:ro" -v "$FAST/fastmodal_multi.py:/root/fastmodal_multi.py:ro")
mounts+=("${drv[@]}")
RUN_USER=root run driver bash -c "cd /root && PYTHONPATH=/opt/modal_stub:/root python3 -c '
import runpy
g = runpy.run_path(\"/root/g2_poc.py\", run_name=\"g2_probe\")
assert g[\"CORE\"] == \"/workspace\", g[\"CORE\"]
print(\"PASS driver imports at /root; CORE\", g[\"CORE\"], \"timeouts\", g[\"_T\"])
for s in g[\"SETTINGS\"]:
    p = g[\"_plan\"](s, \"taobao\", 1e-5)
    print(\"PASS plan\", s, \" \".join(f\"{a}-r{r}\" for a, r in p.get(\"sequence\", ())), \"replay-only\" if p.get(\"replay_only\") else \"\")
'" >> "$LOG" 2>&1 || echo "FAIL driver import (see $LOG)" | tee -a "$LOG"
echo "[local] done in $(( $(date +%s) - t0 )) s; report: $LOG"
echo "[local] PASS $(grep -c 'PASS' "$LOG") / FAIL $(grep -c 'FAIL' "$LOG"); nonzero rc sections:"
grep -E '^##### .*\[rc=[^0]' "$LOG" || echo "  none"
du -sh "$SCRATCH"/* 2>/dev/null
df -h / /home | tail -2
docker ps --filter "name=online-e2e-probe-" --format '{{.Names}}' | sed 's/^/STILL RUNNING: /'
