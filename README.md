# PaddleOCR Docker (GPU / CPU)

PaddleOCR 3.8 + PaddlePaddle 3.2 GPU 版，Ubuntu 24.04 + CUDA 12.6.3。
以 PaddleX 的 OCR pipeline 提供 HTTP 服務，可直接處理 PDF（逐頁）與圖片。

- 使用方式、API 參數、效能調校：[docs/usage/API_USAGE.md](docs/usage/API_USAGE.md)
- 遠端部署、重建、離線搬運、回退：[docs/ops/REMOTE_DEPLOY.md](docs/ops/REMOTE_DEPLOY.md)
- 品質與效能測試：[docs/usage/QUALITY_PERF_TESTING.md](docs/usage/QUALITY_PERF_TESTING.md)
- 資源用量實測：[docs/reports/RESOURCE_USAGE.md](docs/reports/RESOURCE_USAGE.md)
- 優化手法、問題根因與後續工作：[docs/analysis/OPTIMIZATION_REPORT.md](docs/analysis/OPTIMIZATION_REPORT.md)
- 記憶體調校、多文件併發設計：[docs/analysis/](docs/analysis/)
- 待辦清單：[docs/TODOLIST.md](docs/TODOLIST.md)
- 全部文件索引：[docs/README.md](docs/README.md)

> 容器內的 CUDA 版本不可超過 host driver 支援的上限（`nvidia-smi` 右上角的 `CUDA Version`）。
> 預設 12.6.3 需要 driver ≥ 550.x；driver 較新時可改 `.env` 的 `CUDA_VERSION` 與 `PADDLE_CU_INDEX`（見「CUDA 版本對照」）。

## 前置條件（GPU 主機）

| 項目 | 要求 |
|------|------|
| NVIDIA Driver | ≥ 550.x（CUDA 12.6）；若要用 CUDA 13 需 ≥ 580.x |
| Docker | ≥ 24.0 + `docker compose` v2 |
| NVIDIA Container Toolkit | 已安裝並啟用 |
| GPU | 至少 1 張 NVIDIA GPU（預設 OCR 模型約需 1.5 GB VRAM） |
| 網路 | build 需連外網（pip）；第一次啟動要下載模型，離線主機見「模型快取」 |

### 驗證 host 環境

```bash
nvidia-smi                          # driver 版本
docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
bash verify-env.sh                  # wheel / base image 是否存在（需外網）
```

## 快速開始

```bash
cp .env.example .env                # 依實際環境調整
./build.sh                          # 建置 image
./run.sh start                      # 啟動（第一次會下載模型）
./run.sh status                     # 確認健康
./run.sh test                       # 產生 2 頁測試 PDF 並 OCR
./run.sh test path/to/file.pdf      # 用自己的 PDF 測試，印出每頁文字
./run.sh test-layout                # 送一張小表格圖，檢查版面辨識回傳的表格（第一次會下載約 850 MB 模型）
./run.sh ocr  path/to/file.pdf      # 輸出完整 JSON
```

在伺服器上驗收（品質、速度、RAM、VRAM，產生一份報告）：

```bash
./check-server.sh           # 不改任何設定
./check-server.sh --oom     # 再測 VRAM 不足時會不會改用 CPU，會短暫佔滿那張 GPU
```

## 在 GPU 主機上部署

```bash
# 1. 將整個專案目錄傳到 remote server（或 git clone）
scp -r paddle_docker/ <user>@<host>:<部署目錄>/

# 2. SSH 到 GPU 主機
ssh <user>@<host>
cd <部署目錄>/paddle_docker

# 3. 確認 GPU 可用
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi

# 4. 建置 + 啟動
cp .env.example .env
./build.sh
./run.sh start
./run.sh status
```

## API

服務由 `server/` 提供：PaddleX serving，加上逐頁處理、文字層直讀、低分重跑、段落合併、版面與表格辨識、結果快取、存取控制與記憶體回收。完整說明見 [docs/usage/API_USAGE.md](docs/usage/API_USAGE.md)。

| 端點 | 方法 | 說明 |
|------|------|------|
| `/health` | GET | 健康檢查 |
| `/status` | GET | 目前的裝置、是否已改用 CPU、請求數、快取 |
| `/ocr` | POST | OCR 識別，**JSON** 請求（不是 multipart） |

請求格式：

```json
{"file": "<base64 內容或 URL>", "fileType": 0, "visualize": false}
```

- `fileType`：`0` = PDF、`1` = 圖片；省略時依 URL 副檔名判斷
- `visualize`：服務端預設會附上視覺化圖片（每頁 3 張 base64），只要文字時請帶 `false`
- 其他可選參數：`useDocOrientationClassify`、`useDocUnwarping`、`useTextlineOrientation`、
  `textDetLimitSideLen`、`textRecScoreThresh`、`visualize` 等
- `pages: "1-5,8"` 只處理指定的頁；`mergeLines: true` 合併成段落；`layout: true` 回傳含表格的 markdown（需要 `OCR_LAYOUT=1`，預設已開）
- 有設定 `OCR_API_KEY` 時，要帶 `Authorization: Bearer <key>`
- 回應：`result.ocrResults[]` 每頁一筆，文字在 `prunedResult.rec_texts`，框在 `prunedResult.rec_boxes`

```bash
B64=$(base64 -w0 sample.pdf)
curl -fsS -X POST http://localhost:8866/ocr \
  -H 'Content-Type: application/json' \
  -d "{\"file\":\"${B64}\",\"fileType\":0,\"visualize\":false}"
```

大檔請把 JSON 寫進檔案再用 `--data-binary @req.json`（`run.sh` 就是這樣做的），避免超過命令列長度上限。

## 服務設定

更新版本後，舊的 `.env` 不會有新參數：`./run.sh start` 與 `restart` 會自動補上預設值，已經存在的值只提醒、不更動。
手動檢查用 `./sync-env.sh -n`，修改用 `./sync-env.sh --set 參數=值`。

| 位置 | 內容 | 生效方式 |
|------|------|----------|
| `config/OCR.yaml` | pipeline 預設：偵測縮放（最長邊 1600）、要載入哪些模型（預設不載入 UVDoc 展平） | `./run.sh restart` |
| `.env` 的 `OCR_PIPELINE_CONFIG` | 改用其他 yaml；設 `OCR` 會回到 PaddleX 官方原始預設 | `./run.sh restart` |
| `.env` 的 `OCR_DEVICE` | `auto`（預設）用 GPU，沒有 GPU 或 GPU 出錯時自動改用 CPU；`cpu` 強制用 CPU | `./run.sh restart` |
| `.env` 的 `OCR_GPU_RETRY_SECONDS` | 因 GPU 出錯改用 CPU 後，幾秒後再試 GPU，預設 `60`；連續失敗時每次加倍，最長 30 分鐘 | `./run.sh restart` |
| `.env` 的 `OCR_PRECISION` | `auto`（預設）GPU 用 FP16；`fp32` 用原始精度。CPU 一律 FP32 | `./run.sh restart` |
| `.env` 的 `OCR_DEVICE_ARGMAX` | `1`（預設）辨識結果在 GPU 上取最大值，結果相同、較快；`0` 為 PaddleX 原始做法 | `./run.sh restart` |
| `.env` 的 `OCR_RELEASE_MEMORY` | `1`（預設）每個請求後歸還 VRAM 與 RAM；`0` 關閉 | `./run.sh restart` |
| `.env` 的 `OCR_IDLE_UNLOAD_SECONDS` | 閒置幾秒後卸載模型，預設 `600`，`0` 關閉。VRAM 降到約 0.1 GB，下一個請求多約 2 秒 | `./run.sh restart` |
| `.env` 的 `OCR_MAX_PAGES` | 單一請求的 PDF 頁數上限，預設 `100`，超過回 `422`；`0` 不限。PaddleX 原本會默默只處理前 10 頁 | `./run.sh restart` |
| `.env` 的 `OCR_TEXT_LAYER` | `1`（預設）PDF 頁有可信的文字層時直接取文字，不做 OCR；`0` 一律 OCR | `./run.sh restart` |
| `.env` 的 `OCR_RETRY_LOW_RATIO` | 低分文字佔一頁字數的比例達到這個值就用更高解析度重跑，預設 `0.02`，`0` 關閉 | `./run.sh restart` |
| `.env` 的 `OCR_CACHE_MB` | 結果快取的記憶體上限，預設 `64`，`0` 關閉 | `./run.sh restart` |
| `.env` 的 `OCR_PAGES_IN_PROGRESS` | 同時處理幾頁，讓 CPU 準備與 GPU 推論重疊，預設 `2`；`1` 關閉。CPU 模式固定一頁 | `./run.sh restart` |
| `.env` 的 `OCR_LAYOUT` | `1`（預設）允許版面與表格辨識，請求帶 `layout: true` 時才載入模型；`0` 關閉。第一次使用時下載約 850 MB 模型，載入後多用約 1.4 GB VRAM | `./run.sh restart` |
| `.env` 的 `OCR_API_KEY` | API 金鑰，預設留空不驗證。`/health` 與 `/status` 不需要金鑰 | `./run.sh restart` |
| `.env` 的 `OCR_MAX_FILE_MB` | 單一檔案大小上限，預設 `100`，超過回 `413`；`0` 不限 | `./run.sh restart` |
| `.env` 的 `OCR_MAX_REQUESTS` | 同時接受幾個請求（含排隊中的），預設 `8`，超過回 `429`；`0` 不限 | `./run.sh restart` |
| `.env` 的 `OCR_ALERT_WEBHOOK` | GPU 失效改用 CPU、以及恢復時，POST 通知到這個網址，預設留空 | `./run.sh restart` |
| `.env` 的 `PADDLE_PDX_PDF_RENDER_SCALE` | PDF 渲染倍率，預設 `2.0`；調低可省 RAM，但小字辨識率會下降 | `./run.sh restart` |

相對官方預設，縮小偵測尺寸讓 10 頁 A4 快約 7 倍；FP16 與 GPU 取最大值再快約 1.6 倍。
整張卡的 VRAM 峰值約 0.65 GB，有頁面重跑時約 1.3 GB（官方預設約 3.9 GB），處理完後回落到約 0.4 GB。
數據見 [docs/reports/RESOURCE_USAGE.md](docs/reports/RESOURCE_USAGE.md)，原理見 [docs/analysis/MEMORY_TUNING.md](docs/analysis/MEMORY_TUNING.md)。
中文辨識的測試資料與評估方法見 [docs/usage/ZH_TESTING.md](docs/usage/ZH_TESTING.md)。
要再加速、評估 CPU 模式或了解瓶頸，見 [docs/analysis/PERFORMANCE.md](docs/analysis/PERFORMANCE.md)。

## GPU 與 CPU

同一個 image 可以在有或沒有 GPU 的主機上執行，由 `OCR_DEVICE` 決定：

| `OCR_DEVICE` | 有 GPU 的主機 | GPU 出錯時（例如 VRAM 不足） | 沒有 GPU 的主機 |
|--------------|--------------|------------------------------|----------------|
| `auto`（預設） | GPU | 自動改用 CPU，從出錯那頁接著做；之後自動再試 GPU | CPU，log 會有警告 |
| `cpu` | CPU，不佔用 GPU | — | CPU |

```bash
./run.sh start                  # 自動判斷
OCR_DEVICE=cpu ./run.sh start   # 這次指定 CPU（優先於 .env）
curl -s http://localhost:8866/status   # 目前用哪個裝置、是否已降級、原因
```

- **降級後 `/health` 仍是正常的，只是慢約 10 倍**。請設定 `OCR_ALERT_WEBHOOK` 接收通知，或監控 `/status` 的 `fallbackActive`
- 啟動時就判定 GPU 不能用（驅動問題）的話，修好後要 `./run.sh restart` 才會回到 GPU
- 不透過 `run.sh`、直接用 compose 時，沒有 GPU 的主機要疊加 CPU 設定：
  `docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d`（需要 Compose 2.24 以上）
- 直接用 `docker run` 時，加 `--gpus all` 就會用 GPU，不加就用 CPU。**一定要加 `--init`**（compose 已設定），
  否則 Paddle 遇到致命錯誤時，服務會卡住而不會重啟
- CPU 比 GPU 慢數倍，建議改用 small 模型，見 [docs/analysis/PERFORMANCE.md](docs/analysis/PERFORMANCE.md) 1.3 節

## 模型快取

模型下載到容器內 `/models`（`PADDLE_PDX_CACHE_HOME`），掛載自 host 的 `PADDLEOCR_MODELS_DIR`（預設 `./models`），
重建容器不會重新下載。

離線 / 內網主機：建議用離線包（映像內含模型、一鍵部署），見
[docs/ops/REMOTE_DEPLOY.md](docs/ops/REMOTE_DEPLOY.md) 第 3 節。要自己搬模型時：
1. 在可連網的機器上 `./run.sh start` 一次，等模型下載完成
2. 把 `./models/` 整個複製到目標主機的 `PADDLEOCR_MODELS_DIR`
3. 目標主機 `.env` 設 `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`（要啟用檢查時必須**留空**，寫 `False` 也會被當成 true）

## CUDA 版本對照

| Host Driver | `CUDA_VERSION` | `BASE_FLAVOR` | `UBUNTU_VERSION` | `PADDLE_CU_INDEX` |
|-------------|----------------|---------------|------------------|-------------------|
| 535.x       | 12.3.2         | cudnn9-runtime | 22.04           | cu123             |
| 550.x / 560.x | 12.6.3       | base（已驗證） | 24.04            | cu126             |
| 575.x+      | 12.9.1         | base          | 24.04            | cu129             |
| 580.x+      | 13.0.2         | base          | 24.04            | cu130             |

`BASE_FLAVOR=base` 只在 cu126 實測過。其他組合若 build 時出現「沒有帶 nvidia-cudnn」的錯誤，
改用 `cudnn-runtime`（CUDA 12.3.2 用 `cudnn9-runtime`）。

`CUDA_VERSION` 必須寫完整三段（`12.6` 會找不到 base image）。
2026-12 查官方索引：cu126 有 Paddle 3.0.0–3.3.x；cu129、cu130 有 3.3.x / 3.4.0。

## 多 GPU 自動挑選

容器啟動時 `select-gpu.sh`（entrypoint）會用 `nvidia-smi` 查詢所有卡
（採樣 3 次取平均，降低 util 快照噪聲），用**加權分數**挑最合適的一張：

```
分數 = W_MEM × (mem_used / mem_total) + W_UTIL × (util / 100)
```

- **記憶體項**防 OOM（VRAM 不夠直接炸掉）
- **利用率項**防算力爭用（SM 被別的工作佔走，推論變慢）
- 挑分數最低的卡，設 `CUDA_VISIBLE_DEVICES` 後再啟動服務（容器內一律是 `gpu:0`）

```
[select-gpu] 偵測到 4 張 GPU（採樣 3 次，權重 mem=50/util=50）:
[select-gpu]   GPU 0: mem 22938/24576 MiB (93%), util 100%, score 9650
[select-gpu]   GPU 1: mem 1204/24576 MiB (4%), util 3%, score 350
[select-gpu]   GPU 2: mem 13516/24576 MiB (54%), util 67%, score 6050
[select-gpu]   GPU 3: mem 890/24576 MiB (3%), util 0%, score 150
[select-gpu] ✓ 挑選 GPU 3（score 150）
```

| 環境變數 | 預設 | 行為 |
|----------|------|------|
| `PADDLE_GPU_INDEX` | 留空 | 自動加權挑選；設 `2` 則強制用 GPU 2 |
| `PADDLE_GPU_ALL` | `0` | `1` = 不限制，暴露所有卡（serving 仍只用第一張） |
| `PADDLE_GPU_WEIGHT_MEM` | `50` | 記憶體權重（怕 OOM 調高，如 70） |
| `PADDLE_GPU_WEIGHT_UTIL` | `50` | 利用率權重（怕慢調高，如 70）；`0` = 純記憶體規則 |
| `PADDLE_GPU_SAMPLES` | `3` | 採樣次數（每次間隔 1 秒） |

> 挑選只發生在**容器啟動時**。若之後其他任務佔滿該卡，需 `./run.sh restart`
> 重新挑選。挑中的卡若已用 ≥ 90% 記憶體會印警告。

## 除錯

```bash
./run.sh logs                       # 即時 log（含模型下載進度）
docker exec -it paddleocr bash      # 進入容器
docker exec paddleocr python3 -c "import paddle; paddle.utils.run_check()"
```
