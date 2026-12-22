# 效能瓶頸、image 大小與閒置記憶體

> 日期：2026-12-23。測試環境是 4 GB 筆電 GPU、12 核 CPU，主機上同時有其他容器在跑，
> 秒數有約 ±20% 的雜訊；比較請看同一批量測內的相對差異。

## 1. 一個請求的時間花在哪裡（critical path）

PaddleX OCR pipeline 對每份 PDF 依序做：

```
解碼 base64 ─▶ 渲染所有頁 ─▶ 文件方向分類 ─▶ 文字偵測 ─▶ 裁切文字行 ─▶ 文字行方向分類 ─▶ 文字辨識 ─▶ 組 JSON
   CPU            CPU            GPU            GPU          CPU             GPU                GPU        CPU
```

各階段單獨計時（10 頁、300 行，`PP-OCRv6_medium`，渲染倍率 2.0）：

| 階段 | 時間 | 佔比（約） | 備註 |
|------|------|-----------|------|
| PDF 渲染 | 1.3–2.4 s | 7% | 測試檔的頁面比 A4 大（渲染出 3308×4678）；一般 A4 約只要一半 |
| 文件方向分類 | 0.8 s | 3% | 每頁 1 次 |
| 文字偵測（最長邊 1600） | 2.8 s | 10% | 縮到 960 可降到 1.1 s |
| 文字行方向分類 | 2.6 s | 9% | 每行 1 次 |
| **文字辨識** | **18.4 s** | **約 70%** | **瓶頸**，每行約 61 ms |

整條 pipeline 跑完約 25 秒，GPU 平均使用率約 53%，有一半時間 GPU 在等 CPU（前後處理與資料搬移）。

### 對速度與記憶體各有什麼效果（實測）

| 調整 | 10 頁耗時 | 準確率 | 記憶體 | 建議 |
|------|----------|--------|--------|------|
| 現行（medium 偵測 + medium 辨識） | 基準 | 中文 CER 0.07% | 基準 | — |
| **辨識換成 `PP-OCRv6_small_rec`** | 約 -25% | CER 0.15%（1358 字多錯 1 字） | 相近 | 速度優先時採用 |
| **偵測與辨識都換成 small** | **約 -48%（31 → 16 s）** | CER 0.15% | 相近 | 速度優先時採用，**先用真實文件驗證** |
| 關掉文件方向分類（請求帶 `useDocOrientationClassify: false`） | 約 -13% | 掃描件頁面上下顛倒時會辨識失敗 | — | 確定文件方向都正確時 |
| 關掉文字行方向分類（`useTextlineOrientation: false`） | 約 -13% | 文件中有倒置的文字行時會出錯 | — | 一般橫書文件可以關 |
| 偵測最長邊 1600 → 960 | 偵測本身 -60%，整體約 -10% | 小字可能漏偵測 | VRAM 峰值下降 | 字大的文件可用 |
| 辨識 batch 6 → 16 / 32 | **變慢** 25–30% | — | VRAM 上升 | 不要調大 |
| 每份請求 5–10 頁（切大 PDF） | 每頁最快（2.4–2.9 s） | — | RAM 峰值約 2 GiB，100 頁時 3.8 GiB | 見 [CONCURRENCY_DESIGN.md](CONCURRENCY_DESIGN.md) |
| 渲染倍率 2.0 → 1.5 | 渲染與傳輸略快 | 小字辨識率下降 | RAM 峰值 -15% | 視文件字體大小 |

說明：

- 辨識的耗時和「行數 × 每行長度」成正比，和頁面像素無關（每行都會縮放成固定高度）。
  所以渲染倍率、偵測尺寸對總時間影響不大，**換辨識模型才是主要槓桿**。
- batch 變大反而變慢：同一個 batch 會補齊到最長那一行的寬度，長短行混在一起時浪費的運算更多。
- 換模型的方法：把 `config/OCR.yaml` 的 `model_name` 改成 `PP-OCRv6_small_det` / `PP-OCRv6_small_rec`，
  `./run.sh restart`，第一次啟動會下載新模型。改完用 `python3 tests/zh/eval_ocr.py` 和真實文件驗證準確率。
- 還有 `PP-OCRv6_tiny_*` 更快、更不準，沒有實測。

### 尚未採用的加速方式

| 方式 | 預期效果 | 為何沒做 |
|------|---------|---------|
| PaddleX 高性能推論（`use_hpip`，TensorRT / ONNX Runtime） | 辨識可能快 1.5–3 倍 | 要另外安裝 ultra-infer 外掛與 TensorRT，image 會再大數 GB，第一次啟動要建引擎；需要在目標 GPU 上實測 |
| FP16 推論 | 辨識變快、VRAM 減半 | Paddle Inference 的 FP16 需要 TensorRT 或另外轉換模型 |
| 多副本 / 佇列 | 吞吐隨 worker 數增加 | 見 [CONCURRENCY_DESIGN.md](CONCURRENCY_DESIGN.md)；不會讓單一份文件變快，除非按頁切給多個 worker |

## 2. image 為什麼要 10 GB

`docker history` 與容器內 `du` 的結果（瘦身前，10.5 GB）：

| 內容 | 大小 | 有沒有用到 |
|------|------|-----------|
| base image `cudnn-runtime` 內建的 CUDA 函式庫（`/usr/local/cuda-12.6/lib64`） | 1.8 GB | **沒有**：Paddle 載入的是 pip 套件裡的 cuBLAS 等 |
| base image 內建的 cuDNN、NCCL（`/usr/lib/x86_64-linux-gnu`） | 1.1 GB | **重複**：pip 也帶了一份 cuDNN |
| pip `nvidia-*` 套件 | 2.7 GB | 大部分有用；NCCL（多卡通訊）、cuFFT、cuSPARSELt、CUPTI、cuFile 共約 0.8 GB 沒載入 |
| Paddle 本體（`paddle/libs`、`libpaddle.so`） | 3.1 GB | FlashAttention 系列 0.94 GB 沒載入，其餘有用 |
| 其他 Python 套件（OpenCV、pandas、modelscope…） | 約 0.5 GB | 多數是 PaddleX 依賴 |
| 系統套件、Python | 約 0.3 GB | 有用 |

判斷依據：服務跑完 OCR 後讀 `/proc/<pid>/maps`，列出實際載入的 `.so`。

### 瘦身做法（已實作）

1. **base image 改成 `nvidia/cuda:<版本>-base-ubuntu24.04`**（`BASE_FLAVOR=base`）：只含 CUDA runtime 與 GPU 環境變數，
   CUDA 函式庫全部由 Paddle 的 pip 套件提供。build 時會檢查 pip 有沒有帶 cuDNN，沒有就停下來並提示改回 `cudnn-runtime`。
2. **刪掉不會載入的函式庫**（`PRUNE_UNUSED_LIBS=1`），和 pip install 在同一層刪，image 才會真的變小。

| | 瘦身前 | 瘦身後 |
|---|---|---|
| image 大小 | 10.5 GB | **5.71 GB** |
| `/opt/venv`（Python 套件） | 6.6 GB | 4.9 GB |
| `/usr/local/cuda-12.6` | 2.0 GB | 0.15 GB |
| 系統的 cuDNN / NCCL | 1.1 GB | 0 |

瘦身後驗證：`./run.sh test` 正常、中文評估 CER 0.07%（與瘦身前相同）、30 頁請求正常、VRAM 回落正常。

改 Dockerfile 前，先用暫時容器模擬（把這些檔案移開後跑完整 OCR），GPU 正常、300 行全對。

### 還可以再縮、但沒做的

| 做法 | 可省 | 代價 |
|------|------|------|
| 刪 `paddle/libs/libcinnapi.so`（CINN 編譯器，0.1 GB） | 0.1 GB | 它在啟動時會被載入，刪了會失敗 |
| 換 Paddle CPU 版 | 約 5 GB | 不能用 GPU |
| 用 PaddleX 的 ONNX Runtime 推論取代 Paddle | 可能 2–4 GB | 要改推論後端並重新驗證，準確率與速度未知 |
| 多階段建置 | 幾乎沒有 | 這個 image 沒有編譯步驟，套件本身就是大頭 |

## 3. 閒置時的記憶體

| 狀態 | RAM（程序實際佔用） | VRAM |
|------|-------------------|------|
| 剛啟動、還沒收到請求 | 0.5–0.6 GiB | 約 240 MiB |
| 處理中（10 頁） | 峰值約 2 GiB | 峰值約 1.5 GB |
| 處理完、閒置（現行；30 頁請求後實測 0.71 GiB） | 0.6–1.0 GiB | 約 430–460 MiB |

已實作的回收（`OCR_RELEASE_MEMORY=1`，預設開啟）：

1. 推論結束時：縮小每個 predictor 的記憶體池、清空 CUDA 快取（VRAM 1.5 GB → 460 MiB）
2. **讓 PaddleX 不再握著上一個請求的資料**：原本 30 頁請求後閒置 RAM 停在 2.0 GiB，修正後約 1.0 GiB
3. 回應送出後：完整 `gc` + `malloc_trim`

細節與查證過程見 [MEMORY_TUNING.md](MEMORY_TUNING.md) 3.1 節。

### 想讓閒置再更低的選項（未實作）

| 做法 | 閒置可降到 | 代價 |
|------|-----------|------|
| 閒置 N 分鐘後卸載模型，下個請求再載入 | RAM 約 0.4 GiB、VRAM 約 240 MiB（只剩 CUDA context） | 第一個請求多約 5 秒載入時間；PaddleX app 持有 pipeline 物件，要改 serving 的生命週期 |
| 閒置時停掉容器，由前端或佇列在有工作時啟動 | 0 | 冷啟動約 30–60 秒（載入 Paddle 與模型），適合批次、不適合互動 |
| 佇列 worker 每處理 N 個 chunk 自動重啟 OCR 程序 | 回到剛啟動的水準 | 見 [CONCURRENCY_DESIGN.md](CONCURRENCY_DESIGN.md) 4.3，需要先有佇列 |
