#!/bin/bash
# H20e TP4 launcher for 8x H20-3e (78 SM) using vllm/vllm-openai:v0.35.0.
# Mounts the overlay Python files and pre-built SM90a extensions read-only.
# H20 TP4 tuned RS V3 + DTail kernels are enabled by default; set
# HOPPER_NO_SHARDED_RS=1 / HOPPER_NO_DTAIL=1 to use the previous safe fallbacks.
# H20 TP4 lossless12 M>8 guard is applied in overlay model.py.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/kernels/build}"
MODEL_HOST="${MODEL_HOST:?Set MODEL_HOST to the host path of the DeepSeek-V4.1-Flash-1214 checkpoint}"
IMG="${IMG:-vllm/vllm-openai:v0.35.0}"
CONTAINER_NAME="${CONTAINER_NAME:-h20-tp4-vllm35-opt}"
GPU_DEVICES="${GPU_DEVICES:-0,1,2,3}"
HOST_PORT="${HOST_PORT:-8000}"
BIND_ADDR="${BIND_ADDR:-0.0.0.0}"
VLLM_SITE="/usr/local/lib/python3.14/dist-packages/vllm"
OVERLAY="${OVERLAY:-1}"

# Branch h20-tp4-rs-dtail: both new TP4 kernels passed H20 correctness/stress and full-stack A/B.
# Empty values are falsy in the Python gates, so the kernels are ON unless explicitly disabled.
# To revert to the previous safe profile set these to 1 (the gates test presence/truthiness, not "0").
export HOPPER_NO_SHARDED_RS="${HOPPER_NO_SHARDED_RS:-}"
export HOPPER_NO_DTAIL="${HOPPER_NO_DTAIL:-}"

# Model/run configuration: tested H20e TP4 defaults.
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-flash}"
NUM_SPEC="${NUM_SPEC:-5}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-60}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-auto}"
USE_RUST_FRONTEND="${USE_RUST_FRONTEND:-1}"
ENGRAM_USE_THP="${ENGRAM_USE_THP:-0}"
DRAFT_HEAD_QUANT="${DRAFT_HEAD_QUANT:-none}"

CACHE_ROOT="${CACHE_ROOT:-${HOME}/.cache/h20-port-tp4}"
mkdir -p "${CACHE_ROOT}/vllm" "${CACHE_ROOT}/triton" "${CACHE_ROOT}/tilelang" "${CACHE_ROOT}/hf" "${CACHE_ROOT}/flashinfer"

EXTRA_ARGS=()
if [ "${OVERLAY}" = "1" ]; then
  while IFS= read -r -d '' f; do
    rel="${f#${REPO_ROOT}/overlay/vllm/}"
    EXTRA_ARGS+=(-v "${f}:${VLLM_SITE}/${rel}:ro")
  done < <(find "${REPO_ROOT}/overlay/vllm" -type f -print0 | sort -z)
fi
EXTRA_ARGS+=(-v "${BUILD_DIR}:/opt/build:ro")

if [ -z "${DRAFT_HEAD_QUANT}" ] || [ "${DRAFT_HEAD_QUANT}" = "none" ] || [ "${DRAFT_HEAD_QUANT}" = "bf16" ]; then
  DRAFT_HEAD_JSON="null"
else
  DRAFT_HEAD_JSON="\"${DRAFT_HEAD_QUANT}\""
fi
if [ "${ENGRAM_USE_THP}" = "1" ]; then
  ENGRAM_JSON='{"cpu_offload":true,"use_thp":true}'
else
  ENGRAM_JSON='{"cpu_offload":true}'
fi
if [ -n "${SPECULATIVE_CONFIG_JSON:-}" ]; then
  SPEC_JSON="${SPECULATIVE_CONFIG_JSON}"
elif [ "${DRAFT_HEAD_QUANT}" = "none" ] || [ "${DRAFT_HEAD_QUANT}" = "bf16" ]; then
  SPEC_JSON="{\"method\":\"dspark\",\"num_speculative_tokens\":${NUM_SPEC},\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":false}"
else
  SPEC_JSON="{\"method\":\"dspark\",\"num_speculative_tokens\":${NUM_SPEC},\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":false,\"draft_lm_head_quantization\":\"${DRAFT_HEAD_QUANT}\"}"
fi
# By default emit NO --compilation-config, matching the tested TP4 profile.
# Optionally pass an explicit JSON via COMPILE_JSON (e.g. author's cudagraph_capture_sizes).
COMPILE_ARGS=()
if [ -n "${COMPILE_JSON:-}" ]; then
  COMPILE_ARGS+=(--compilation-config "${COMPILE_JSON}")
fi

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
docker run -d --name "${CONTAINER_NAME}" \
  --restart "${RESTART_POLICY:-unless-stopped}" \
  --gpus "\"device=${GPU_DEVICES}\"" \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --security-opt label=disable \
  -p "${BIND_ADDR}:${HOST_PORT}:8000" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_USE_RUST_FRONTEND="${USE_RUST_FRONTEND}" \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
  -e VLLM_KEEP_PAGE_CACHE=1 \
  -e TILELANG_CACHE_DIR=/root/.tilelang \
  -e TRITON_CACHE_DIR=/root/.triton \
  -e VLLM_CACHE_ROOT=/root/.cache/vllm \
  -e HOPPER_KERNEL_BUILD_DIR=/opt/build \
  -e HOPPER_NO_MOE="${HOPPER_NO_MOE:-}" \
  -e HOPPER_NO_MOE_V4="${HOPPER_NO_MOE_V4:-}" \
  -e HOPPER_NO_ROUTER_V6="${HOPPER_NO_ROUTER_V6:-}" \
  -e HOPPER_NO_MHC_V3="${HOPPER_NO_MHC_V3:-}" \
  -e HOPPER_NO_MHC_V2="${HOPPER_NO_MHC_V2:-}" \
  -e HOPPER_NO_LMHEAD12="${HOPPER_NO_LMHEAD12:-}" \
  -e HOPPER_NO_IDX_SM90="${HOPPER_NO_IDX_SM90:-}" \
  -e HOPPER_NO_ATTN="${HOPPER_NO_ATTN:-}" \
  -e HOPPER_NO_DTAIL="${HOPPER_NO_DTAIL:-}" \
  -e HOPPER_DTAIL_BF16="${HOPPER_DTAIL_BF16:-}" \
  -e HOPPER_NO_SHARDED_RS="${HOPPER_NO_SHARDED_RS:-}" \
  -e HOPPER_NO_SHARDED_RS_V3="${HOPPER_NO_SHARDED_RS_V3:-}" \
  -e HOPPER_NO_SHARDED_RS_V2="${HOPPER_NO_SHARDED_RS_V2:-}" \
  -e HOPPER_NO_REJ="${HOPPER_NO_REJ:-}" \
  -e HOPPER_NO_VERIFY_SEAM="${HOPPER_NO_VERIFY_SEAM:-}" \
  -e HOPPER_NO_FUSED_META="${HOPPER_NO_FUSED_META:-}" \
  -e HOPPER_NO_METAGRAPH="${HOPPER_NO_METAGRAPH:-}" \
  -e HOPPER_NO_PREP="${HOPPER_NO_PREP:-}" \
  -e HOPPER_NO_GEMV_V7="${HOPPER_NO_GEMV_V7:-}" \
  -e HOPPER_NO_WQA_SK="${HOPPER_NO_WQA_SK:-}" \
  -e HOPPER_NO_WOB="${HOPPER_NO_WOB:-}" \
  -e HOPPER_NO_PUB="${HOPPER_NO_PUB:-}" \
  -e HOPPER_NO_AUX_MMA="${HOPPER_NO_AUX_MMA:-}" \
  -e HOPPER_NO_FUSED_MLA="${HOPPER_NO_FUSED_MLA:-}" \
  -e HOPPER_NO_MERGE="${HOPPER_NO_MERGE:-}" \
  -e HOPPER_NO_MLA_PDL="${HOPPER_NO_MLA_PDL:-}" \
  -e HOPPER_NO_INPLACE_INV_ROPE="${HOPPER_NO_INPLACE_INV_ROPE:-}" \
  -e HOPPER_NO_ENGRAM_PF="${HOPPER_NO_ENGRAM_PF:-}" \
  -e HOPPER_NO_PREFILL_MOE="${HOPPER_NO_PREFILL_MOE:-}" \
  -e HOPPER_NO_PREFILL_MISC="${HOPPER_NO_PREFILL_MISC:-}" \
  -e HOPPER_NO_PREFILL_SP="${HOPPER_NO_PREFILL_SP:-}" \
  -e HOPPER_NO_DRAFT_PREP="${HOPPER_NO_DRAFT_PREP:-}" \
  -e HOPPER_NO_REPEMB="${HOPPER_NO_REPEMB:-}" \
  -e HOPPER_USE_TARGET_MOE_PUB="${HOPPER_USE_TARGET_MOE_PUB:-}" \
  -e HOPPER_USE_MONOLITHIC_MEGA="${HOPPER_USE_MONOLITHIC_MEGA:-}" \
  -v "${CACHE_ROOT}/vllm:/root/.cache/vllm" \
  -v "${CACHE_ROOT}/triton:/root/.triton" \
  -v "${CACHE_ROOT}/tilelang:/root/.tilelang" \
  -v "${CACHE_ROOT}/hf:/root/.cache/huggingface" \
  -v "${CACHE_ROOT}/flashinfer:/root/.cache/flashinfer" \
  -v "${MODEL_HOST}:/models:ro" \
  "${EXTRA_ARGS[@]}" \
  "$IMG" \
  --host 0.0.0.0 --port 8000 \
  --model /models \
  --served-model-name "$SERVED_MODEL_NAME" \
  --trust-remote-code \
  --tensor-parallel-size 4 \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --long-prefill-token-threshold 2048 \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-model-len "$MAX_MODEL_LEN" \
  --enable-chunked-prefill --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --tokenizer-mode deepseek_v41 \
  --engram-config "${ENGRAM_JSON}" \
  --speculative-config "${SPEC_JSON}" \
  --additional-config '{"dspark_fused_markov": true}' \
  "${COMPILE_ARGS[@]}" \
  --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --enable-prompt-tokens-details \
  --safetensors-load-strategy=prefetch \
  --default-chat-template-kwargs '{"thinking":true,"reasoning_effort":"high"}' \
  --disable-access-log-for-endpoints /metrics

echo "Started ${CONTAINER_NAME}: host 127.0.0.1:${HOST_PORT} -> container 8000, GPUs ${GPU_DEVICES}, overlay=${OVERLAY}"
