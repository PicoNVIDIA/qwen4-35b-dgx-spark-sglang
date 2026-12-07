#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch the experimental Qwen4-35B-A3B pure-SGLang recipe on 1x DGX Spark (GB10, SM121).
#
# Zero host Python dependencies required: if the checkpoint is not present locally
# and HF_REPO is set, this script pulls it automatically using the SGLang container
# image and then starts the OpenAI-compatible server.
#
# Optional env vars:
#   HF_REPO        Hugging Face model repo ID to auto-download if MODEL_DIR is empty
#   MODEL_DIR      $HOME/.cache/qwen4-spark/Qwen4-35B-A3B-NVFP4-DGX-Spark (default)
#   KV_DTYPE       bfloat16 (default, 1.03M lossless) | fp8_e4m3 (2.04M) | fp4_e4m3_block16 (3.45M)
#   PORT           8000 (default)
#   CONTEXT_LEN    1048576 (default)
#   MEM_FRAC       0.74 (default)
#   HF_TOKEN       Optional Hugging Face token
#   SGLANG_IMAGE   lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd}"
HF_REPO="${HF_REPO:-piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark}"
HF_DIR="${HF_DIR:-$HOME/.cache/huggingface}"
MODEL_DIR="${MODEL_DIR:-$HOME/.cache/qwen4-spark/Qwen4-35B-A3B-NVFP4-DGX-Spark}"
KV_DTYPE="${KV_DTYPE:-bfloat16}"
PORT="${PORT:-8000}"
CONTEXT_LEN="${CONTEXT_LEN:-1048576}"
MEM_FRAC="${MEM_FRAC:-0.74}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-spark-sglang}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B-Spark}"

mkdir -p "$MODEL_DIR" "$HF_DIR" "$HOME/.cache/sglang"

# Auto-download the self-contained bundle (target + dflash2 + 64K packed shortlist) if missing
if [ ! -f "$MODEL_DIR/config.json" ] \
   || [ ! -f "$MODEL_DIR/dflash2/model.safetensors" ] \
   || [ ! -f "$MODEL_DIR/shortlist/shortlist_65536_lm_head.safetensors" ]; then
  if [ -z "$HF_REPO" ]; then
    echo "ERROR: bundle not found in $MODEL_DIR and HF_REPO is unset." >&2
    echo "Pass MODEL_DIR=/path/to/bundle or HF_REPO=<owner>/<repo> ./scripts/serve.sh" >&2
    exit 1
  fi
  echo "Downloading $HF_REPO into $MODEL_DIR ..."
  docker run --rm \
    --user "$(id -u):$(id -g)" \
    -v "$MODEL_DIR:/model" \
    -v "$HF_DIR:/hf" \
    -e HF_HOME=/hf \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e HF_REPO="$HF_REPO" \
    "$SGLANG_IMAGE" \
    python3 -c '
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=os.environ["HF_REPO"],
    local_dir="/model",
    token=os.environ.get("HF_TOKEN") or None,
)
print("Download complete.")
'
fi

docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

exec docker run -d --name "$CONTAINER_NAME" \
  --gpus all \
  --cpuset-cpus="5-9,15-19" \
  --ipc=host --network=host \
  -v "$HF_DIR:/hf" \
  -v "$MODEL_DIR:/model:ro" \
  -v "$HOME/.cache/sglang:/root/.cache/sglang" \
  -v "$REPO_DIR/patches/dflash_shortlist.py:/sgl-workspace/sglang/python/sglang/srt/models/dflash.py:ro" \
  -v "$REPO_DIR/patches/dflash_worker_v2.py:/sgl-workspace/sglang/python/sglang/srt/speculative/dflash_worker_v2.py:ro" \
  -v "$REPO_DIR/patches/qwen3_5.py:/sgl-workspace/sglang/python/sglang/srt/models/qwen3_5.py:ro" \
  -v "$REPO_DIR/patches/fp8_utils.py:/sgl-workspace/sglang/python/sglang/srt/layers/quantization/fp8_utils.py:ro" \
  -v "$REPO_DIR/patches/hyperconnection.py:/sgl-workspace/sglang/python/sglang/srt/layers/hyperconnection.py:ro" \
  -v "$REPO_DIR/patches/qwen4_exp.py:/sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py:ro" \
  -e HF_HOME=/hf \
  -e HF_HUB_OFFLINE=1 \
  -e HF_MODULES_CACHE=/tmp/hf_modules \
  -e SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1 \
  -e SGLANG_QWEN4_NVFP4_DRAFT=1 \
  -e SGLANG_QWEN4_NVFP4_DRAFT_MARLIN=1 \
  -e SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1 \
  -e SGLANG_QWEN4_DRAFT_SHORTLIST=/model/shortlist/shortlist_65536_lm_head.safetensors \
  "$SGLANG_IMAGE" \
  python3 -m sglang.launch_server \
    --model-path /model \
    --served-model-name "$SERVED_MODEL_NAME" \
    --trust-remote-code \
    --no-ple-offload-embedding \
    --kv-cache-dtype "$KV_DTYPE" \
    --mem-fraction-static "$MEM_FRAC" \
    --context-length "$CONTEXT_LEN" \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path /model/dflash2 \
    --speculative-draft-attention-backend fa4 \
    --reasoning-parser qwen4 \
    --tool-call-parser qwen4 \
    --host 0.0.0.0 --port "$PORT"
