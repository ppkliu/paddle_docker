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

## 1. 第一次部署（遠端可連外網）

```bash
ssh <user>@<host>
cd <部署目錄>
git clone https://github.com/ppkliu/paddle_docker.git
cd paddle_docker
cp .env.example .env            # 依主機調整（port、GPU 挑選、模型來源）
./build.sh                      # 約 20–30 分鐘，主要在下載 base image 與 Paddle wheel
./run.sh start                  # 第一次會下載約 200 MB 模型到 ./models
./run.sh status
./run.sh test                   # 2 頁測試 PDF，兩頁都應印出文字
```

私有 repo 需先在遠端 `gh auth login`，或改用 SSH 網址 clone。

## 2. 程式更新後重建（日常流程）

```bash
cd <部署目錄>/paddle_docker
git pull --ff-only
docker tag paddleocr:latest paddleocr:prev     # 保留舊 image，回退用
./build.sh                                     # 沒改到的 layer 會走快取，通常幾分鐘
./run.sh restart                               # down + up，會重新挑選 GPU
./run.sh status && ./run.sh test
```

| 改了什麼 | 需要做的事 |
|----------|------------|
| `Dockerfile`、`select-gpu.sh`、`server/`、版本參數 | `./build.sh` + `./run.sh restart` |
| `config/OCR.yaml` | `./run.sh restart`（compose 有掛載 `./config`，不需重建） |
| `docker-compose.yml`、`.env` | `./run.sh restart`（容器要重建才會讀到新的 env，`docker restart` 不夠） |
| 只有 `run.sh` / 文件 | 不需重建 |
| 完全重來（懷疑快取壞掉） | `./build.sh --no-cache`，會重新下載全部套件 |

`.env` 不在版控，`git pull` 不會覆蓋它。但新版若在 `.env.example` 加了新設定，要自己比對補上：

```bash
diff <(grep -oE '^[A-Z_]+=' .env.example | sort) <(grep -oE '^[A-Z_]+=' .env | sort)
```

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
  寧可失敗也不要變慢時，在 `.env` 設 `OCR_DEVICE=gpu`。
- **`.env` 裡舊的 `CUDNN_TAG`**：2026-12-23 起改用 `BASE_FLAVOR`（預設 `base`），舊變數會被忽略，不影響建置。
  build 時若出現「沒有帶 nvidia-cudnn」，表示這個 Paddle 版本要用 `BASE_FLAVOR=cudnn-runtime`。
- **換模型或升級 Paddle 後出現 `cannot open shared object file`**：可能是被 `PRUNE_UNUSED_LIBS` 刪掉的函式庫
  （NCCL、cuFFT、FlashAttention 等）被用到了。`.env` 設 `PRUNE_UNUSED_LIBS=0` 重建。
