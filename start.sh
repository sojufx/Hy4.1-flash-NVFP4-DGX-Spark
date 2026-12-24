#!/usr/bin/env bash
# Serves Hy4.1-flash (NVFP4) on one DGX Spark, OpenAI-compatible, on localhost.
set -euo pipefail
cd "$(dirname "$0")"
MODEL_DIR=${MODEL_DIR:-$HOME/models/Hy4.1-flash-NVFP4}   # keep it on an SSD: the Engram tables are read from here while it runs
STATE_DIR=${STATE_DIR:-$PWD/state}
IMAGE=${IMAGE:-hy41-flash-spark:nvfp4}
NAME=${NAME:-hy41-flash}
PORT=${PORT:-8000}
TRUNK=${TRUNK:-w4a16}      # w4a16 = 4-bit dense layers (fastest) | fp8 | bf16 (as in the checkpoint)
DRAFT=${DRAFT:-3}          # draft tokens per step (1-7), 0 = off
CONTEXT=${CONTEXT:-131072}
SEQS=${SEQS:-4}
MEMORY=${MEMORY:-0.86}
CHUNK=${CHUNK:-2048}       # prompt tokens per step
spec=(); if [[ $DRAFT != 0 ]]; then spec=(--speculative-config "{\"method\":\"dfly\",\"num_speculative_tokens\":$DRAFT}"); fi
mkdir -p "$STATE_DIR/autotune"
docker run -d --name "$NAME" --gpus all --ipc host --oom-score-adj 900 -p "127.0.0.1:$PORT:8001" \
  -v "$MODEL_DIR:/model:ro" -v "$PWD/chat_template.jinja:/chat_template.jinja:ro" \
  -v "$NAME-kernels:/root/.cache/flashinfer" -v "$STATE_DIR/autotune:/autotune-cache" \
  -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/autotune-cache -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_HY4_TRUNK="$TRUNK" \
  "$IMAGE" serve /model --host 0.0.0.0 --port 8001 --served-model-name hy4.1-flash \
  --engram-config '{"disk_offload":true}' --moe-backend flashinfer_cutlass --mm-encoder-attn-backend TORCH_SDPA \
  --dtype bfloat16 --trust-remote-code --chat-template /chat_template.jinja \
  --reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice --enable-prompt-tokens-details \
  --max-num-seqs "$SEQS" --max-model-len "$CONTEXT" --max-num-batched-tokens "$CHUNK" \
  --gpu-memory-utilization "$MEMORY" --limit-mm-per-prompt '{"image":1,"video":0}' "${spec[@]}" "$@"
echo "starting; ready when: curl -sf http://127.0.0.1:$PORT/health"
