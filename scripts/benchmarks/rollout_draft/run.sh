#!/usr/bin/env bash
# One-node A/B of the rollout server with and without its speculative draft (decode_bench.py's docstring says how a
# repeat is measured). Usage, from the checkout root on a GPU host with Docker:
#   HALO_SCRATCH=<large dir> HF_HOME=<large dir>/hf VLLM_CUDA_DEVICES=0 \
#     bash scripts/benchmarks/rollout_draft/run.sh [config.json] [decode|e2e] [compose|process]
# The vLLM image is VLLM_IMAGE (default the compose file's halo:vllm-0.32.0; the prebuilt one is
# public.ecr.aws/whitecircle/halo:vllm-0.32.0). Results land in $HALO_SCRATCH/rollout-draft-bench/<time>/.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="${1:-$here/configs/gpt-oss-20b-gsm8k-eagle3.json}"
mode="${2:-decode}"
launcher="${3:-compose}"
: "${HALO_SCRATCH:?set HALO_SCRATCH to a large host directory outside the checkout}"
: "${HF_HOME:=$HALO_SCRATCH/hf}"
export HALO_SCRATCH HF_HOME
out="$HALO_SCRATCH/rollout-draft-bench/$(date -u +%Y%m%dT%H%M%SZ)"
python3 "$here/decode_bench.py" ab --config "$config" --out-dir "$out" --mode "$mode" --launcher "$launcher"
echo "results: $out/ab.json"
