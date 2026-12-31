# 離線版映像：在 paddleocr:latest 上加入模型與離線設定，內網 docker load 後就能用。
# 由 offline/pack-offline.sh 建置，build context 是專案根目錄。
ARG BASE_IMAGE=paddleocr:latest
FROM ${BASE_IMAGE}

COPY --chmod=755 models/official_models/ /models/official_models/
COPY --chmod=755 models/fonts/ /models/fonts/
COPY offline/smoke.py /app/offline/smoke.py
# 部署腳本用它產生 .env
COPY --from=meta env.offline /app/offline/env.offline

# 不連外檢查模型來源（PaddleX 把任何非空字串都當成 true）
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
