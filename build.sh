#!/usr/bin/env bash
# build.sh — 建置 PaddleOCR Docker image
# 用法:
#   ./build.sh                       # 預設 CUDA 12.6.3 + cu126
#   CUDA_VERSION=12.9.1 PADDLE_CU_INDEX=cu129 ./build.sh
#   ./build.sh --no-cache            # 跳過 layer cache
set -euo pipefail
cd "$(dirname "$0")"

# 載入 .env（若存在）
if [[ -f .env ]]; then
  set -a; source .env; set +a
fi

CUDA_VERSION="${CUDA_VERSION:-12.6.3}"
BASE_FLAVOR="${BASE_FLAVOR:-base}"
PRUNE_UNUSED_LIBS="${PRUNE_UNUSED_LIBS:-1}"
UBUNTU_VERSION="${UBUNTU_VERSION:-24.04}"
PADDLE_VERSION="${PADDLE_VERSION:-3.2.2}"
PADDLEOCR_VERSION="${PADDLEOCR_VERSION:-3.8.0}"
PADDLE_CU_INDEX="${PADDLE_CU_INDEX:-cu126}"

# nvidia/cuda 的 tag 只有完整三段版本（12.6.3），12.6 這種寫法會 404
if [[ ! "$CUDA_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "ERROR: CUDA_VERSION 必須是完整三段版本（如 12.6.3），目前是 '${CUDA_VERSION}'"
  exit 1
fi

# CUDA 版本要和 Paddle wheel 索引一致（12.6.3 ↔ cu126）
CUDA_MM="${CUDA_VERSION%.*}"
EXPECTED_CU="cu${CUDA_MM//./}"
if [[ "$PADDLE_CU_INDEX" != "$EXPECTED_CU" ]]; then
  echo "WARNING: CUDA_VERSION=${CUDA_VERSION} 對應 ${EXPECTED_CU}，但 PADDLE_CU_INDEX=${PADDLE_CU_INDEX}"
fi

# 驗證 host driver 是否支援
if command -v nvidia-smi &>/dev/null; then
  DRIVER_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  DRIVER_MAJOR="${DRIVER_VER%%.*}"
  echo "Host NVIDIA driver: ${DRIVER_VER}"
  if [[ "$CUDA_VERSION" == 13.* && "$DRIVER_MAJOR" -lt 580 ]]; then
    echo "ERROR: CUDA ${CUDA_VERSION} 需要 driver >= 580.x，目前 ${DRIVER_VER}"
    echo "請改用 CUDA_VERSION=12.6.3 + PADDLE_CU_INDEX=cu126，或升級 host driver"
    exit 1
  fi
else
  echo "WARNING: nvidia-smi 不可用（非 GPU 機器或 driver 未安裝）"
fi

NO_CACHE_FLAG=()
if [[ "${1:-}" == "--no-cache" ]]; then
  NO_CACHE_FLAG=(--no-cache)
fi

echo "=== Building PaddleOCR image ==="
echo "  Base:         nvidia/cuda:${CUDA_VERSION}-${BASE_FLAVOR}-ubuntu${UBUNTU_VERSION}"
echo "  Prune libs:   ${PRUNE_UNUSED_LIBS}"
echo "  PaddlePaddle: ${PADDLE_VERSION} (${PADDLE_CU_INDEX})"
echo "  PaddleOCR:    ${PADDLEOCR_VERSION}"
echo ""

docker build \
  "${NO_CACHE_FLAG[@]}" \
  --build-arg CUDA_VERSION="${CUDA_VERSION}" \
  --build-arg BASE_FLAVOR="${BASE_FLAVOR}" \
  --build-arg PRUNE_UNUSED_LIBS="${PRUNE_UNUSED_LIBS}" \
  --build-arg UBUNTU_VERSION="${UBUNTU_VERSION}" \
  --build-arg PADDLE_VERSION="${PADDLE_VERSION}" \
  --build-arg PADDLEOCR_VERSION="${PADDLEOCR_VERSION}" \
  --build-arg PADDLE_CU_INDEX="${PADDLE_CU_INDEX}" \
  -t paddleocr:latest \
  .

echo ""
echo "=== Build complete: paddleocr:latest ==="
docker images paddleocr:latest
