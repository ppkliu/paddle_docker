ARG CUDA_VERSION=12.6.3
ARG UBUNTU_VERSION=24.04
# base image 種類。預設 base：只有 CUDA runtime 與 GPU 環境變數（約 0.2 GB）。
# paddlepaddle-gpu（cu126 起）的 wheel 會用 pip 帶進自己要的 cuBLAS / cuDNN 等函式庫，
# 實測執行時只載入 pip 那份，cudnn-runtime 內建的約 3 GB CUDA / cuDNN 完全沒用到。
# 若某個 Paddle 版本的 wheel 沒有帶 nvidia-* 套件，改用 cudnn-runtime（CUDA 12.3.2 是 cudnn9-runtime）。
# CUDA 版本必須寫完整三段。
ARG BASE_FLAVOR=base
FROM nvidia/cuda:${CUDA_VERSION}-${BASE_FLAVOR}-ubuntu${UBUNTU_VERSION}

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
ARG BASE_FLAVOR
# 1 = 刪掉 OCR 推論不會載入的函式庫（約 1.7 GB）：多卡通訊 NCCL、FFT、稀疏矩陣、
# profiler、GPUDirect Storage，以及 Paddle 的 FlashAttention。必須和 pip install 在同一層，
# 刪除才會讓 image 變小。若日後換模型或 Paddle 版本後出現找不到 .so 的錯誤，設 0 重建。
ARG PRUNE_UNUSED_LIBS=1

RUN pip install --upgrade pip setuptools wheel && \
    pip install \
        "paddlepaddle-gpu==${PADDLE_VERSION}" \
        -i "https://www.paddlepaddle.org.cn/packages/stable/${PADDLE_CU_INDEX}/" && \
    pip install "paddleocr==${PADDLEOCR_VERSION}" && \
    paddlex --install serving -y && \
    SP="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" && \
    if [ "${BASE_FLAVOR}" = "base" ] && [ ! -d "${SP}/nvidia/cudnn" ]; then \
        echo "ERROR: paddlepaddle-gpu ${PADDLE_VERSION} (${PADDLE_CU_INDEX}) 沒有帶 nvidia-cudnn，BASE_FLAVOR=base 無法執行；改用 cudnn-runtime" >&2; \
        exit 1; \
    fi && \
    if [ "${PRUNE_UNUSED_LIBS}" = "1" ]; then \
        rm -rf "${SP}/nvidia/nccl" "${SP}/nvidia/cufft" "${SP}/nvidia/cuda_cupti" \
               "${SP}/nvidia/cufile" "${SP}/cusparselt" \
               "${SP}"/paddle/libs/libflashattn*.so "${SP}/paddle/libs/libflashmaskv2.so" ; \
    fi

# 1 = 安裝版面與表格辨識需要的套件（約 240 MB）。OCR_LAYOUT 的預設值跟著它，模型在第一次使用時下載
ARG INSTALL_LAYOUT=1
RUN if [ "${INSTALL_LAYOUT}" = "1" ]; then \
        pip install "paddlex[ocr]==$(python3 -c 'from importlib.metadata import version; print(version("paddlex"))')" ; \
    fi

# 沒有 GPU 的主機也能用同一個 image：取出 NVIDIA 官方的 libcuda stub（約 70 KB）。
# 只有 select-gpu.sh 判定用 CPU 時才會加進 LD_LIBRARY_PATH。
RUN CUDA_MM="$(echo "${CUDA_VERSION%.*}" | tr . -)" && cd /tmp && apt-get update && \
    apt-get download "cuda-driver-dev-${CUDA_MM}" && \
    dpkg-deb -x cuda-driver-dev-*.deb stub && \
    mkdir -p /opt/cuda-stub && \
    cp "$(find stub -path '*stubs/libcuda.so' | head -n 1)" /opt/cuda-stub/libcuda.so.1 && \
    LD_LIBRARY_PATH=/opt/cuda-stub python3 -c "import paddle; paddle.set_device('cpu')" && \
    rm -rf stub cuda-driver-dev-*.deb /var/lib/apt/lists/*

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
ENV OCR_DEVICE=auto \
    OCR_GPU_RETRY_SECONDS=60 \
    OCR_PRECISION=auto \
    OCR_DEVICE_ARGMAX=1 \
    OCR_PIPELINE_CONFIG=/app/config/OCR.yaml \
    OCR_RELEASE_MEMORY=1 \
    OCR_IDLE_UNLOAD_SECONDS=600 \
    OCR_MAX_PAGES=100 \
    OCR_TEXT_LAYER=1 \
    OCR_RETRY_LOW_RATIO=0.02 \
    OCR_CACHE_MB=64 \
    OCR_PAGES_IN_PROGRESS=2 \
    OCR_LAYOUT=${INSTALL_LAYOUT} \
    OCR_MAX_FILE_MB=100 \
    OCR_MAX_REQUESTS=8

# OCR serving port
EXPOSE 8866

# 第一次啟動要下載模型，start-period 放寬
HEALTHCHECK --interval=30s --timeout=10s --start-period=600s --retries=3 \
    CMD curl -fsS http://localhost:8866/health || exit 1

ENTRYPOINT ["/usr/local/bin/select-gpu.sh"]
# PaddleOCR 3.x 的 HTTP 服務由 PaddleX 提供（paddleocr CLI 沒有 --serve），server/serve.py 包了一層。
# select-gpu.sh 決定用 GPU 或 CPU；GPU 時已用 CUDA_VISIBLE_DEVICES 限定單卡，容器內永遠是 gpu:0。
CMD ["python3", "/app/server/serve.py", "--host", "0.0.0.0", "--port", "8866"]
