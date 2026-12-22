#!/usr/bin/env bash
# verify-env.sh — 驗證 PaddleOCR Docker 建置環境
# 用途：確認 PaddlePaddle CUDA wheel、PaddleOCR 版本、nvidia/cuda base image 可用性
# 用法：bash verify-env.sh   （在要 build 的主機上執行，需可連外網）
set -uo pipefail

if ! curl -fsS --max-time 10 -o /dev/null https://pypi.org/simple/; then
  echo "ERROR: 連不到外網（pypi.org），以下檢查結果都不可信，請在可連網的主機上執行"
  exit 1
fi

echo "=== PaddlePaddle GPU wheel 各 CUDA 版本 (stable, cp312) ==="
for cu in cu130 cu129 cu126 cu123 cu118; do
  echo "--- $cu ---"
  out=$(curl -fsS --max-time 15 "https://www.paddlepaddle.org.cn/packages/stable/$cu/paddlepaddle-gpu/" 2>/dev/null \
    | grep -oE 'paddlepaddle_gpu-[0-9]+\.[0-9]+\.[0-9]+-cp312' | sed 's/-cp312//' | sort -uV | tail -3)
  echo "${out:-(無 wheel 或無法連線)}"
done

echo "=== PaddleOCR latest (PyPI) ==="
curl -fsS --max-time 15 https://pypi.org/pypi/paddleocr/json 2>/dev/null \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print('version:', d['info']['version']); print('requires_python:', d['info']['requires_python'])" \
  || echo "(無法取得)"

echo "=== nvidia/cuda base image 是否存在（200 = 存在）==="
for t in 13.0.2-base-ubuntu24.04 12.9.1-base-ubuntu24.04 12.6.3-base-ubuntu24.04 12.6.3-cudnn-runtime-ubuntu24.04; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "https://hub.docker.com/v2/repositories/nvidia/cuda/tags/$t")
  echo "$t -> $code"
done
