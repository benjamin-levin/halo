#!/bin/bash
# Runs "$@" inside the vLLM 0.32.0 venv with the environment of Halo's server image (Dockerfile.vllm, server-release
# stage): the patch hooks and the NCCL shim on PYTHONPATH, Model Runner V2, the pinned libnccl, dev routes on.
# The Halo (NGC) image's LD_LIBRARY_PATH names its own torch 2.11 lib dirs; RUNPATH loses to LD_LIBRARY_PATH, so
# every dist-packages entry is dropped here or the venv's torch 2.13 would load the trainer's libtorch.
set -e
VENV=/opt/vllm-venv
kept=""
IFS=: read -ra parts <<< "${LD_LIBRARY_PATH:-}"
for p in "${parts[@]}"; do
  case "$p" in *dist-packages*|*site-packages*|"") ;; *) kept="${kept:+$kept:}$p" ;; esac
done
export LD_LIBRARY_PATH="$kept"
export VIRTUAL_ENV="$VENV"
export PATH="$VENV/bin:$PATH"
export PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0
nccl=$(ls "$VENV"/lib/python3*/site-packages/nvidia/nccl/lib/libnccl.so.2 2>/dev/null | head -1)
[ -n "$nccl" ] && export VLLM_NCCL_SO_PATH="$nccl"
unset PYTHONHOME UV_SYSTEM_PYTHON UV_BREAK_SYSTEM_PACKAGES
exec "$@"
