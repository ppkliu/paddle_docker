ARG CUDA_VERSION=12.6.3
ARG UBUNTU_VERSION=24.04
# NVIDIA 新版 tag 用 "cudnn"（不帶主版本號），舊版（如 12.3.2 / ubuntu22.04）是 "cudnn9"。
# CUDA 版本必須寫完整三段。
ARG CUDNN_TAG=cudnn
FROM nvidia/cuda:${CUDA_VERSION}-${CUDNN_TAG}-runtime-ubuntu${UBUNTU_VERSION}

ARG CUDA_VERSION
LABEL description="PaddleOCR GPU serving (PaddleX OCR pipeline, CUDA ${CUDA_VERSION})"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv \
        curl ca-certificates \
        libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 24.04 的系統 Python 受 PEP 668 保護，不能直接 pip install，改用 venv
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# PaddlePaddle GPU + PaddleOCR + PaddleX serving 依賴
ARG PADDLE_VERSION=3.2.2
ARG PADDLEOCR_VERSION=3.8.0
ARG PADDLE_CU_INDEX=cu126

RUN pip install --upgrade pip setuptools wheel && \
    pip install \
        "paddlepaddle-gpu==${PADDLE_VERSION}" \
        -i "https://www.paddlepaddle.org.cn/packages/stable/${PADDLE_CU_INDEX}/" && \
    pip install "paddleocr==${PADDLEOCR_VERSION}" && \
    paddlex --install serving -y

# 模型快取（掛 volume 保存，避免每次重建容器都重新下載）
ENV PADDLE_PDX_CACHE_HOME=/models
RUN mkdir -p /models /app/data

WORKDIR /app

# GPU 自動挑選 entrypoint（記憶體 + 利用率加權）
COPY select-gpu.sh /usr/local/bin/select-gpu.sh
RUN chmod +x /usr/local/bin/select-gpu.sh

# serving 進入點（PaddleX serving + 每個請求後回收 GPU 記憶體）與預設 pipeline 設定。
# config/ 也由 compose 掛載，改設定不必重建 image。
COPY server/ /app/server/
COPY config/ /app/config/
ENV OCR_PIPELINE_CONFIG=/app/config/OCR.yaml \
    OCR_RELEASE_MEMORY=1 \
    OCR_MAX_PAGES=100

# OCR serving port
EXPOSE 8866

# 第一次啟動要下載模型，start-period 放寬
HEALTHCHECK --interval=30s --timeout=10s --start-period=600s --retries=3 \
    CMD curl -fsS http://localhost:8866/health || exit 1

ENTRYPOINT ["/usr/local/bin/select-gpu.sh"]
# PaddleOCR 3.x 的 HTTP 服務由 PaddleX 提供（paddleocr CLI 沒有 --serve），server/serve.py 包了一層。
# select-gpu.sh 已用 CUDA_VISIBLE_DEVICES 限定單卡，容器內永遠是 gpu:0。
CMD ["python3", "/app/server/serve.py", "--device", "gpu:0", "--host", "0.0.0.0", "--port", "8866"]
