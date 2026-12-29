# 遠端 GPU 主機：部署、重建、更新與回退

以下 `<部署目錄>` 指遠端放專案的位置，`<host>` 指遠端主機。

## 0. 主機前置條件

```bash
nvidia-smi                                                   # 右上角 CUDA Version ≥ 12.6
docker compose version                                       # compose v2
docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi   # Container Toolkit 正常
df -h /var/lib/docker                                        # 至少 10 GB 可用（image 約 5.7 GB，重建時新舊兩份會並存）
```

driver 低於 550 時，依 [../../README.md](../../README.md) 的「CUDA 版本對照」調整 `.env`。

## 1. 從 GitHub 安裝（遠端可連外網）

以下步驟適用全新安裝；主機上已有舊版時，先做 1.1。

```bash
# 步驟 1：登入並檢查前置條件（第 0 節的指令都要通過）
ssh <user>@<host>
cd <部署目錄>

# 步驟 2：取得程式
git clone https://github.com/ppkliu/paddle_docker.git
cd paddle_docker

# 步驟 3：設定。看 PADDLEOCR_PORT；其他用預設即可（markdown 與表格辨識預設開啟）
cp .env.example .env

# 步驟 4：建置（約 20–30 分鐘，主要在下載 base image 與 Paddle wheel）
./build.sh

# 步驟 5：啟動。第一次會下載約 200 MB 模型到 ./models
./run.sh start
until curl -fs http://localhost:8866/health; do sleep 5; done; echo

# 步驟 6：確認用的是 GPU：device 是 gpu:0、fallbackActive 是 false
curl -s http://localhost:8866/status; echo

# 步驟 7：確認結果正確（2 頁測試 PDF 都有文字；整體 CER 約 0.07%）
./run.sh test
python3 tests/zh/eval_ocr.py

# 步驟 8：驗收並留存報告（data/server-check-*.md，不含主機名稱與 IP）
#         --oom 會短暫佔滿服務所在的 GPU；卡上有其他程式時會自動略過
./check-server.sh --oom
# 也可以用自己的檔案量測效能（約 10 頁）
python3 tests/perf/bench.py <你的.pdf> -c 1 2 -n 10 --json bench-$(date +%F).json
```

- 步驟 6 顯示 `cpu` 時：`lastGpuError` 有原因，也可以看 `docker logs paddleocr 2>&1 | grep select-gpu`。修好後 `./run.sh restart`
- 主機重開機後，容器會跟著 Docker 自動啟動（`restart: unless-stopped`），前提是 Docker 服務有設為開機啟動
- **預設沒有驗證**，能連到這個 port 的人都能使用。建議在 `.env` 設 `OCR_API_KEY`（用 `openssl rand -hex 32` 產生），
  再 `./run.sh restart`；之後呼叫要帶 `Authorization: Bearer <key>`，步驟 7、8 的 Python 工具要先 `export OCR_API_KEY=<key>`
- 金鑰以 HTTP 明文傳送。跨網段時請放在 HTTPS 反向代理後面，並用防火牆限制來源
- 想在 GPU 失效時收到通知，設 `OCR_ALERT_WEBHOOK`（Slack、Mattermost 的 webhook 可直接用）。用 `./run.sh logs` 看有沒有送出失敗

### 1.1 移除舊版後重新安裝

保留舊目錄當備份，確認新版正常後再處理。

```bash
cd <部署目錄>/paddle_docker              # 舊的安裝位置，目錄名稱可能不同
./run.sh stop || docker rm -f paddleocr  # 舊版的容器一定要先移除，否則名稱會衝突
docker tag paddleocr:latest paddleocr:prev
cd .. && mv paddle_docker paddle_docker.old

# 執行第 1 節的步驟 2 與步驟 3，之後把舊的模型與資料搬過來，省去重新下載：
mv ../paddle_docker.old/models ../paddle_docker.old/data .
cp ../paddle_docker.old/.env .env && ./sync-env.sh   # 沿用自訂的值，補上新參數，並列出與預設不同的值

# 接著執行步驟 4 到 8
```

- 模型要用 `mv`，不要用 `cp`：裡面有容器以 root 建立的檔案，一般帳號不能讀，`cp` 會失敗
- 看一下 `sync-env.sh` 列出的「和預設值不同的參數」，不是刻意設定的就改回預設。`OCR_DEVICE` 現在只接受 `auto` 與 `cpu`，設成 `gpu` 會無法啟動
- 要回到舊版：在新目錄 `./run.sh stop`，把 `models`、`data` 搬回 `paddle_docker.old`，
  `docker tag paddleocr:prev paddleocr:latest`，再到舊目錄 `./run.sh start`

## 2. 程式更新後重建（日常流程）

```bash
cd <部署目錄>/paddle_docker
./update.sh                                    # 列出新的 commit，輸入 y 才更新；會提示要不要重新 build
docker tag paddleocr:latest paddleocr:prev     # 保留舊 image，回退用
./build.sh                                     # 沒改到的 layer 會走快取，通常幾分鐘
./run.sh restart                               # down + up，會重新挑選 GPU
./run.sh status && ./run.sh test
```

只想知道有沒有更新時用 `./check-update.sh`，它不更動程式檔案。有未提交的修改、或本機有自己的 commit 時，`update.sh` 會停下來。

用 agentgate 讓 agent 操作時，**登記 `check-update.sh`，不要登記 `update.sh`**：新的程式碼會以擁有者的身分執行，要由你看過再更新。
登記時一定要寫出腳本名稱，沒寫會登記全部的腳本：

```bash
sudo agentgate-admin project add <部署目錄>/paddle_docker run.sh sync-env.sh check-update.sh
```

更新後的完整測試步驟見 [REMOTE_TEST.md](REMOTE_TEST.md)。

| 改了什麼 | 需要做的事 |
|----------|------------|
| `Dockerfile`、`select-gpu.sh`、`server/`、版本參數 | `./build.sh` + `./run.sh restart` |
| `config/OCR.yaml` | `./run.sh restart`（compose 有掛載 `./config`，不需重建） |
| `docker-compose.yml`、`.env` | `./run.sh restart`（容器要重建才會讀到新的 env，`docker restart` 不夠） |
| 只有 `run.sh` / 文件 | 不需重建 |
| 完全重來（懷疑快取壞掉） | `./build.sh --no-cache`，會重新下載全部套件 |

`.env` 不在版控（可能有金鑰），更新程式不會覆蓋它。`./run.sh start` 與 `restart` 會自動執行 `sync-env.sh`，
把 `.env.example` 有而 `.env` 沒有的參數補上預設值。寫入前會備份成 `.env.bak-<時間>`。

```bash
./sync-env.sh -n                     # 只檢查：列出缺少的參數、舊值、和預設值不同的參數
./sync-env.sh                        # 補上缺少的參數
./sync-env.sh --set OCR_LAYOUT=1     # 修改已經存在的值
./run.sh restart                     # 生效
```

**已經存在的值不會自動更動**，只會提醒。舊 `.env` 裡的 `OCR_LAYOUT=0` 就要用 `--set` 改，否則沒有表格與標題。

## 3. 遠端不能連外網（離線搬運）

在可連網、同架構（x86_64）的機器上：

```bash
./build.sh
./run.sh start && ./run.sh test                # 順便把模型下載到 ./models
docker save paddleocr:latest | gzip > paddleocr-image.tar.gz      # 原始 image 約 5.7 GB，壓縮後大小未實測
tar czf paddleocr-models.tar.gz models/
git bundle create paddle_docker.bundle --all                      # 或直接打包整個目錄
```

傳到遠端後：

```bash
docker load < paddleocr-image.tar.gz
git clone paddle_docker.bundle paddle_docker && cd paddle_docker
tar xzf ../paddleocr-models.tar.gz             # 還原成 ./models
cp .env.example .env
#   .env 設 PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
#   （關閉檢查時必須留空；寫 False 也會被當成 true）
./run.sh start && ./run.sh test                # 不要執行 ./build.sh，離線一定會失敗
```

## 4. 回退

```bash
./run.sh stop
docker tag paddleocr:prev paddleocr:latest
git checkout <上一個可用的 commit> -- docker-compose.yml .env.example   # 若 compose 也有改
./run.sh start && ./run.sh test
```

## 5. 已知陷阱

- **目錄改名後容器名稱衝突**：compose 專案名稱取自目錄名稱。舊目錄（例如 `paddle`）起的容器，
  在新目錄執行 `./run.sh restart` 時不會被關掉，`up` 會因為 `container_name: paddleocr` 已存在而失敗。
  先用舊專案名稱關掉：`docker compose -p paddle down`，或直接 `docker rm -f paddleocr`。
- **port 被佔用**：改 `.env` 的 `PADDLEOCR_PORT`。
- **GPU 挑選只在容器啟動時做一次**：別的工作後來佔滿該卡時，用 `./run.sh restart` 重新挑選。
- **健康檢查寬限 600 秒**：第一次啟動下載模型期間，`docker ps` 會顯示 `starting`，屬正常現象。
- **build 時下載中斷**：Paddle wheel 約 1.9 GB，網路不穩時 pip 會自動續傳；若整個 build 失敗，
  重跑 `./build.sh`，已完成的 layer 會走快取。
- **GPU 出錯時會自動改用 CPU**（`OCR_DEVICE=auto`，預設）：服務看起來正常但慢約 10 倍。
  部署後用 `curl -s http://localhost:8866/status` 確認 `device` 是 `gpu:0`、`fallbackActive` 是 `false`，並納入監控。
- **`.env` 裡舊的 `CUDNN_TAG`**：2026-12-23 起改用 `BASE_FLAVOR`（預設 `base`），舊變數會被忽略，不影響建置。
  build 時若出現「沒有帶 nvidia-cudnn」，表示這個 Paddle 版本要用 `BASE_FLAVOR=cudnn-runtime`。
- **換模型或升級 Paddle 後出現 `cannot open shared object file`**：可能是被 `PRUNE_UNUSED_LIBS` 刪掉的函式庫
  （NCCL、cuFFT、FlashAttention 等）被用到了。`.env` 設 `PRUNE_UNUSED_LIBS=0` 重建。
