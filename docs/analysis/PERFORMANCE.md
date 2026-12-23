# 效能瓶頸、加速方法、image 大小與閒置記憶體

> 日期：2026-12-23。測試環境是 4 GB 筆電 GPU、12 執行緒筆電 CPU、8 GB RAM。同一設定重跑約有 ±15% 的差異，
> 伺服器 GPU 的絕對秒數會不同，**請看相對差異，部署後在目標主機重測**。
> 測試資料：「密集」= 10 頁、300 行，每頁渲染成 3308×4678；「中文」= `tests/zh/samples/` 7 頁、65 行。

## 1. 一個請求的時間花在哪裡（critical path）

```
解碼 base64 ─▶ 渲染所有頁 ─▶ 文件方向分類 ─▶ 文字偵測 ─▶ 裁切文字行 ─▶ 文字行方向分類 ─▶ 文字辨識 ─▶ 組 JSON
   CPU            CPU            GPU            GPU          CPU             GPU                GPU        CPU
```

整條路徑是依序執行，所以每一段都在 critical path 上。以下是在正式 pipeline 內插入計時點的結果（密集、10 頁）：

| 階段 | 原始做法 | 佔比 | 現行（A + B，見 1.1） |
|------|------|------|------------------|
| PDF 渲染（pdfium） | 0.9 s | 6% | 0.8 s |
| **文字辨識**（含資料搬移） | **8.5 s** | **59%** | **4.9 s** |
| 文字偵測 | 2.9 s | 20% | 2.1 s |
| 文字行方向分類 | 0.4 s | 3% | 0.4 s |
| 文件方向分類（模型） | 0.05 s | <1% | 0.06 s |
| 裁切文字行（OpenCV） | 0.5 s | 4% | 0.7 s |
| 其他 CPU 前後處理與 Python | 1.2 s | 8% | 1.0 s |
| 解析請求、base64、組 JSON | 0.02 s | <1% | 0.02 s |

**辨識階段裡藏著一個大浪費**：模型對每個時間步輸出 18,710 個字的機率。PaddleX 把整張機率表從 GPU 搬到 CPU，
再用 numpy 找最大值。10 頁共搬 **3 GB**，真正需要的只有每個時間步的一個編號和一個分數。
另一次細分計時中，搬移加上 CPU 找最大值佔總時間的 34%。

### 1.1 有效的加速方法（A 與 B 已套用為服務預設）

GPU、medium 模型，四種設定交錯各跑三輪取平均（只計 pipeline，不含 HTTP 與渲染）：

| 方法 | 密集 10 頁 | 加速 | 中文 CER | 開關（`.env`） |
|------|-----------|------|---------|------|
| PaddleX 原始做法 | 14.7 s | 1.0 | 0.07% | — |
| A. 在 GPU 上取最大值 | 12.7 s | 約 1.15 倍 | 0.07% | `OCR_DEVICE_ARGMAX=1`（預設） |
| B. FP16 半精度 | 11.6 s | 約 1.27 倍 | 0.07% | `OCR_PRECISION=auto`（預設） |
| **A + B（現行預設）** | **9.4 s** | **約 1.57 倍** | 0.07% | 兩者都開 |
| A + B + small 模型 | 4.0 s（單輪） | 約 3.6 倍 | 0.15%（1358 字多錯 1 字） | 改 `config/OCR.yaml`，先用真實文件驗證 |

套用後從 HTTP API 實測（含渲染與傳輸）：10 頁從約 17 秒降到約 10 秒，整張卡的 VRAM 峰值從 1457 降到 **643 MiB**，
處理完後從 459 降到 365 MiB。

結果是否改變（中文測試集加密集 10 頁，含 `returnWordBox`）：

- **A**：整份回應與原始做法完全相同，包括文字、分數、逐字座標
- **B**：分數最多差 0.017。文字只有一處不同（一個半形括號變成正確的全形括號）

切回原始做法：`.env` 設 `OCR_PRECISION=fp32`、`OCR_DEVICE_ARGMAX=0`，再 `./run.sh restart`。

實作在 `server/serve.py`：

- **A**（`_use_device_argmax`）：改用 `predictor.run([tensor])`，輸出留在 GPU，在 GPU 上做 `argmax` / `max`，
  只把每個時間步的編號與分數搬回來，再交給 PaddleX 原本的解碼函式。這依賴 PaddleX 的內部結構：升級後若結構改變，
  服務會記一筆警告並退回原始做法。升級後請比對新舊回應
- **B**（`_set_fp16`）：替偵測與辨識模型設定 `run_mode: paddle_fp16`。Paddle 原生支援，不需要 TensorRT。
  若 `config/OCR.yaml` 已指定 `engine_config.run_mode`，以 yaml 為準
- 兩者都只在 GPU 上啟用。CPU 上改 `run_mode` 會連帶關掉 oneDNN 加速，A 也沒有明顯幫助

### 1.2 效果不大或不建議的調整

| 調整 | 結果 |
|------|------|
| 關掉文件方向分類或文字行方向分類 | 兩者的模型時間合計約 3%，卻會失去方向校正。不值得 |
| 辨識 batch 6 → 16 | 速度沒有差別，個別文字反而會變。維持 6 |
| 偵測最長邊 1600 → 960 | 偵測變快，但小字可能漏掉。字大的文件才考慮 |
| 渲染倍率 2.0 → 1.5 | RAM 峰值 -15%，速度差異小，小字辨識率下降 |

每份請求送 5–10 頁最有效率，見 [CONCURRENCY_DESIGN.md](CONCURRENCY_DESIGN.md) 1.3 節。

### 1.3 沒有 GPU、改用 CPU 會慢多少

oneDNN、10 執行緒，與同一台機器的筆電 GPU（FP32、尚未套用 A + B）相比：


| 模型 | 資料 | GPU 每頁 | CPU 每頁 | CPU 慢幾倍 |
|------|------|---------|---------|-----------|
| medium（預設） | 密集 | 1.5 s | 9.4 s | **約 6.4 倍** |
| medium（預設） | 中文 | 0.65 s | 4.3 s | **約 6.6 倍** |
| small | 密集 | 1.2 s | 3.4 s | 約 2.8 倍 |
| small | 中文 | 0.45 s | 1.4 s | 約 3.2 倍 |

- 與現行 GPU 設定（A + B）相比，medium 的差距約 10 倍。伺服器 GPU 通常更快，差距會更大（未實測）
- 準確率與 GPU 相同。RAM 峰值約 1.3 GiB（small）到 2.0 GiB（medium），量測時每次只送 2–7 頁
- **只有 CPU 時建議用 small 模型**。方法 A 在 CPU 上沒有明顯幫助，因為沒有跨裝置搬移
- **同一個 image 可以跑 GPU 或 CPU**，用 `OCR_DEVICE` 控制（`auto` / `gpu` / `cpu`），見 [README](../../README.md#gpu-與-cpu)。
  GPU 版 Paddle 一載入就需要驅動的 `libcuda.so.1`；沒有 GPU 時，`select-gpu.sh` 改用 image 內 NVIDIA 官方的 stub
  （約 70 KB 的空殼函式庫），所以不必另裝一份 CPU 版 Paddle
- 只在 CPU 主機部署、又在意 image 大小時，可另建只裝 CPU 版 `paddlepaddle` 的 image，測試版約 1.7 GB（目前是 5.7 GB）

### 1.4 哪些部分可以用 Rust 改寫

模型推論跑在 Paddle 的 C++ / CUDA 裡，Rust 改寫不會讓它變快。Rust 能碰的只有 CPU 部分。
套用 A + B 之後，總時間約 9.9 秒（含渲染），CPU 部分如下：

| CPU 部分 | 時間 | 現在的實作 | 用 Rust 改寫的價值 |
|---------|------|-----------|------------------|
| PDF 渲染 | 0.8 s | pdfium（C++） | 無。Rust 也是呼叫同一個 pdfium |
| 裁切文字行 | 0.7 s | OpenCV（C++） | 低。每行都已是原生程式碼，好處只來自多核平行 |
| 影像正規化、縮放、補齊、CTC 解碼、Python 膠水 | 1.0 s | numpy / OpenCV / Python | **中**。可以合併多次記憶體複製，並用多核處理 |
| base64、JSON | 0.02 s | Python 的 C 擴充 | 無 |

上限用 Amdahl 定律估算（**推估值，沒有實作 Rust 版本來驗證**）：

- 可改寫的部分約 1.7 秒，佔 17%。就算變成 0 秒，整體最多快約 1.2 倍
- 比較實際的情況是這部分快 3 倍，整體約快 1.13 倍
- 對照：A + B 只改了幾十行 Python，就快 1.57 倍

所以**不建議為了單份文件的速度改寫成 Rust**。仍嫌慢時依序考慮：

| 做法 | 需要 Rust 嗎 | 效果 |
|------|-------------|------|
| 裁切改用執行緒池（OpenCV 會釋放 GIL） | 不用 | 實測 8 執行緒讓裁切快約 2 倍，整體約省 0.3 秒 |
| 渲染與推論重疊：GPU 處理前一頁時，CPU 先準備下一頁 | 不用 | 最多省下約 2.4 秒的 CPU 時間（推估），也讓整份 PDF 不必同時放在 RAM |
| 前後處理合併成一個 Rust 擴充（PyO3 + rayon） | 要 | 整體約 1.13 倍（推估），要自行維護與 PaddleX 相同的數值行為 |
| **收件 Gateway / 佇列服務** | **適合** | 不會讓單份文件變快，但大檔串流、長連線、佇列排程的 RAM 用量低且穩定。這是最適合用 Rust（axum + tokio）的位置，設計見 [CONCURRENCY_DESIGN.md](CONCURRENCY_DESIGN.md) |
| 整個服務改成 Rust + ONNX Runtime | 要 | 可拿掉 Python 與 Paddle，image 與閒置 RAM 可望變小。推論速度未知，前後處理與準確率要全部重新驗證，風險最高 |

### 1.5 其他尚未採用的方式

| 方式 | 為何沒做 |
|------|---------|
| PaddleX 高性能推論（`use_hpip`，TensorRT / ONNX Runtime） | 要另外安裝外掛，image 會變大，需要在目標 GPU 上實測 |
| 多副本 / 佇列 | 提高的是吞吐量，見 [CONCURRENCY_DESIGN.md](CONCURRENCY_DESIGN.md)；VRAM 峰值因 FP16 降低後，同一張卡能放更多副本 |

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

| 狀態 | RAM（程序實際佔用） | VRAM（整張卡） |
|------|-------------------|------|
| 剛啟動、還沒收到請求 | 0.5–0.6 GiB | 約 240 MiB |
| 處理中（10 頁） | 峰值約 2 GiB | 峰值約 640 MiB（FP32 時約 1.5 GB） |
| 處理完、模型還在 | 0.7–1.0 GiB | 約 365 MiB（FP32 時約 460 MiB） |
| **閒置卸載後** | 0.7–1.0 GiB（不變） | **約 115 MiB** |

已實作的回收（`OCR_RELEASE_MEMORY=1`，預設開啟）：

1. 推論結束時：縮小每個 predictor 的記憶體池、清空 CUDA 快取（VRAM 1.5 GB → 460 MiB）
2. **讓 PaddleX 不再握著上一個請求的資料**：原本 30 頁請求後閒置 RAM 停在 2.0 GiB，修正後約 1.0 GiB
3. 回應送出後：完整 `gc` + `malloc_trim`

細節與查證過程見 [MEMORY_TUNING.md](MEMORY_TUNING.md) 3.1 節。

### 閒置卸載模型（`OCR_IDLE_UNLOAD_SECONDS`，預設 600）

超過設定的秒數沒有 OCR 請求，就卸載全部模型，下一個請求會先重新載入。設 `0` 關閉。

- **效果**：VRAM 降到約 115 MiB，剩下的是 CUDA context，要結束程序才能釋放
- **代價**：下一個請求多約 2–3 秒（模型檔還在系統快取時）。主機 RAM 不足、正在用 swap 時，曾看到載入要 30 秒以上
- **RAM 不會降**：剩下的是 Paddle、CUDA 函式庫與執行緒的記憶體，不是模型
- `/health` 不會重置計時，也不會觸發載入，卸載期間仍回報 `Healthy`
- 卸載與推論在同一條 worker 執行緒執行，不會互相衝突。卸載期間同時進來的請求會排隊，只載入一次
- 共用 GPU 時要注意：卸載後空出來的 VRAM 可能被別的程式用掉，重新載入失敗時，`OCR_DEVICE=auto` 會改用 CPU，`gpu` 會回 `500`、下一個請求再試一次
- `PADDLE_PDX_SERVING_SERIAL_PIPELINE_CALLS=False` 時不會卸載，因為沒有單一 worker 執行緒可以保證安全

驗證：連續 5 次卸載與載入，RAM 與 VRAM 都沒有累積；卸載狀態下同時送 3 個請求都成功；重新載入後中文 CER 不變。

### 想讓閒置再更低的選項（未實作）

| 做法 | 閒置可降到 | 代價 |
|------|-----------|------|
| 閒置時停掉容器，由前端或佇列在有工作時啟動 | RAM 與 VRAM 都是 0 | 要重新載入 Paddle 與模型，適合批次、不適合互動 |
| 佇列 worker 在沒有工作時結束 OCR 程序 | RAM 與 VRAM 都是 0 | 見 [CONCURRENCY_DESIGN.md](CONCURRENCY_DESIGN.md) 4.3，需要先有佇列 |
