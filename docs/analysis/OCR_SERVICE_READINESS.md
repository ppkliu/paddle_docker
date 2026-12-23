# PaddleOCR Docker 設定審查：能否啟動 PDF OCR 服務

> 審查日期：2026-12-22
> 審查對象：`Dockerfile`、`docker-compose.yml`、`.env.example`、`build.sh`、`run.sh`、`select-gpu.sh`
> 驗證方式：查 Docker Hub tag、PaddlePaddle 官方 wheel 索引、下載 `paddleocr==3.8.0` / `paddlex==3.8.0` wheel 讀原始碼

> **狀態（2026-12-22）**：以下問題 1–6 與次要問題中的 `verify-env.sh`、`select-gpu.sh`、`build.sh`
> 都已在同日修正，修正內容即文末「建議修正後的 Dockerfile 重點」。本文保留為修正前的審查紀錄。

## 結論

**目前的設定無法啟動 PDF OCR 服務。** 有 3 個問題會在 build 或啟動時直接失敗，
另有 3 個問題會讓服務起來後也用不了（呼叫格式錯誤、PDF 處理和離線環境沒有準備）。

| # | 嚴重度 | 問題 | 發生在 |
|---|--------|------|--------|
| 1 | 阻斷 | base image tag 不存在 | `docker build` 第一步 |
| 2 | 阻斷 | Ubuntu 24.04 拒絕系統層 `pip install`（PEP 668） | `docker build` |
| 3 | 阻斷 | `paddleocr --serve` 指令不存在 | 容器啟動，進入重啟迴圈 |
| 4 | 功能 | 沒安裝 serving 依賴（fastapi / uvicorn） | 改成正確指令後啟動 |
| 5 | 功能 | API 呼叫格式寫錯（multipart 和 JSON） | `run.sh test`、client 端 |
| 6 | 環境 | 模型在第一次推論時才從外網下載，沒有掛載快取 | 內網或離線主機 |

GPU 挑選（`select-gpu.sh`）、compose 的 GPU 保留、log 輪替這幾塊沒有問題。

---

## 阻斷問題

### 1. base image tag 不存在

`Dockerfile` 組出的 tag 是 `nvidia/cuda:12.6-cudnn9-runtime-ubuntu24.04`。

| tag | Docker Hub 回應 |
|-----|-----------------|
| `12.6-cudnn9-runtime-ubuntu24.04`（Dockerfile 目前用的） | 404 |
| `12.6.3-cudnn9-runtime-ubuntu24.04`（`verify-env.sh` 檢查的） | 404 |
| `12.6.3-cudnn-runtime-ubuntu24.04` | **200** |

NVIDIA 在 CUDA 12.x 新版改用 `cudnn`（不帶主版本號）的命名，也沒有 `12.6` 這種只寫兩段版本的 tag。

**修正**：`CUDA_VERSION=12.6.3`，並把 tag 裡的 `cudnn${CUDNN_VERSION}` 改成 `cudnn`。
`verify-env.sh` 檢查的 tag 清單也要一起改，否則它驗證的是一個本來就不存在的 tag。

### 2. Ubuntu 24.04 的 pip 會拒絕安裝

Ubuntu 24.04 的系統 Python（3.12）帶有 `EXTERNALLY-MANAGED` 標記。
`pip3 install --upgrade pip` 和之後的 `pip3 install` 都會以
`error: externally-managed-environment` 失敗。

**修正（擇一）**：
- 建 venv：`python3 -m venv /opt/venv` 加上 `ENV PATH=/opt/venv/bin:$PATH`（建議）
- 或在 Dockerfile 設 `ENV PIP_BREAK_SYSTEM_PACKAGES=1`，並拿掉升級 pip 的那一步（Debian 版 pip 無法被自己升級）

### 3. `paddleocr --serve` 不存在

讀 `paddleocr 3.8.0` 的 `_cli.py`：`paddleocr` CLI 只有子指令（`ocr`、`doc_parser`、
`install_hpi_deps`、`genai_server` 等），頂層參數只有 `-v`，**沒有 `--serve` / `--port`**。
容器一啟動就會報參數錯誤並退出，加上 `restart: unless-stopped`，結果是無限重啟。

PaddleOCR 3.x 的 HTTP 服務是由它依賴的 PaddleX 提供（`paddlex_cli.py` 有 `--serve`、`--host`、`--port`、`--pipeline`）：

```dockerfile
CMD ["paddlex", "--serve", "--pipeline", "OCR", "--device", "gpu:0", "--port", "8866"]
```

`select-gpu.sh` 已經用 `CUDA_VISIBLE_DEVICES` 把容器限制在一張卡上，所以容器內永遠是 `gpu:0`。
`PADDLE_GPU_ALL=1` 時也只會用到 `gpu:0`，因為 basic serving 不會把工作分散到多張卡。

---

## 功能問題

### 4. serving 依賴沒有安裝

`paddleocr` 只拉 `paddlex[ocr-core]`。serving 需要的 `fastapi`、`uvicorn`、`starlette`、
`filetype`、`aiohttp` 等在 `paddlex[serving]` extra 裡。`paddlex --serve` 少了它們就會啟動失敗。

```dockerfile
RUN pip install "paddleocr==${PADDLEOCR_VERSION}" && paddlex --install serving
```

### 5. API 呼叫格式

PaddleX OCR serving（`schemas/ocr.py`）的端點與格式：

| 端點 | 方法 | 內容 |
|------|------|------|
| `/health` | GET | 有此端點，`HEALTHCHECK` 可以照用 |
| `/ocr` | POST | **JSON**：`{"file": "<base64 或 URL>", "fileType": 0}` |

`fileType`：`0` = PDF、`1` = 圖片；省略時從 URL 副檔名推斷。
PDF 會逐頁處理，回應的 `result.ocrResults` 每頁一筆。

`run.sh test` 和 `README.md` 的 API 表都寫成 multipart 上傳（`-F file=@...`），
服務會回 422。PDF 測試請求的正確寫法：

```bash
B64=$(base64 -w0 sample.pdf)
curl -fsS -X POST http://localhost:8866/ocr \
  -H 'Content-Type: application/json' \
  -d "{\"file\":\"${B64}\",\"fileType\":0}"
```

PDF 解析靠 `pypdfium2`。它已經包含在 `paddlex[ocr-core]` 與 `[serving]` 裡，不必另外安裝。
OCR pipeline 只回文字框和辨識結果。如果需要版面、表格或 Markdown 輸出，
要改用 `PP-StructureV3` pipeline（已實作，見 [API_USAGE.md](../usage/API_USAGE.md) 的「版面與表格」）。

### 6. 模型下載與快取

模型不在 image 裡，第一次推論時才從外網（HuggingFace / BOS）下載到容器內的 `~/.paddlex`。
因此會有兩個後果：
- 每次重建容器都會重新下載，而 `HEALTHCHECK` 的 `start-period=120s` 可能不夠等。
- 內網主機連不到外網時，第一個請求就會失敗。

**修正**：掛載模型快取，並在可連網的機器上預先下載：

```yaml
volumes:
  - ./models:/root/.paddlex
```

`./data:/app/data` 目前沒有程式使用，可以保留作為輸入檔區，或直接移除。

---

## 次要問題與風險

- **`verify-env.result.txt` 不能證明環境可用**：所有 wheel 查詢都是空白，Docker Hub 查詢全是 `000`，
  代表執行的那台主機根本連不到外網。這份結果不能當作「已驗證」的依據
  （見 [../reports/verify-env.result.txt](../reports/verify-env.result.txt)）。
- **`verify-env.sh` 的 wheel 查詢路徑錯誤**：它抓的是 `/packages/stable/<cu>/`，但 wheel 清單在
  `/packages/stable/<cu>/paddlepaddle-gpu/` 下，即使能連網也會顯示空白。
- **PaddlePaddle 版本偏舊**：`cu126` 索引上 3.0.0 的 cp312 wheel 存在，可以裝，但目前已有 3.2.2、3.3.x。
  PaddleOCR 3.8 是否完整支援 Paddle 3.0.0 尚未驗證，建議升到 3.2.2 以上，build 後實際跑一次 PDF 確認。
- **README / 驅動升級文件的「沒有 cu130 wheel」已經過時**：官方索引的 `cu129`、`cu130` 都已有 3.3.x / 3.4.0。
  目標主機的 driver 若低於 575/580，仍必須用 cu126，但「升級 driver 後能否改用 CUDA 13」的答案已經變成「可以」。
- **`select-gpu.sh`**：如果 `nvidia-smi` 回報 `[N/A]`（MIG 模式或部分卡），整數運算會失敗，
  在 `set -e` 下容器會直接退出。未開 MIG 時不受影響。
- **`build.sh`**：driver 版本用字串比較（`"$DRIVER_VER" < "580"`）。三位數主版本下結果正確，但不夠穩健。

## 建議修正後的 Dockerfile 重點

```dockerfile
ARG CUDA_VERSION=12.6.3
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv curl ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

ARG PADDLE_VERSION=3.2.2
ARG PADDLEOCR_VERSION=3.8.0
ARG PADDLE_CU_INDEX=cu126
RUN pip install --upgrade pip && \
    pip install "paddlepaddle-gpu==${PADDLE_VERSION}" \
        -i "https://www.paddlepaddle.org.cn/packages/stable/${PADDLE_CU_INDEX}/" && \
    pip install "paddleocr==${PADDLEOCR_VERSION}" && \
    paddlex --install serving

# ... select-gpu.sh / EXPOSE / HEALTHCHECK 不變 ...
ENTRYPOINT ["/usr/local/bin/select-gpu.sh"]
CMD ["paddlex", "--serve", "--pipeline", "OCR", "--device", "gpu:0", "--port", "8866"]
```

`docker-compose.yml`、`.env.example`、`build.sh` 的 `CUDA_VERSION` 預設值也要同步改成 `12.6.3`。
