# 記憶體分析：降低峰值與改善回收

> **2026-12-23 更新**：服務已改成逐頁渲染，RAM 峰值不再隨頁數增加，本文「每頁 22 MiB」的數字是改動前的。現況見 [PERFORMANCE.md](PERFORMANCE.md) 1.6 節。

> 日期：2026-12-22。數據來自 4 GB VRAM 筆電級 GPU 的 A/B 實測，完整數字見
> [../reports/RESOURCE_USAGE.md](../reports/RESOURCE_USAGE.md) 第 5 節。

## 1. 記憶體花在哪裡

一個 PDF 請求的流程與各階段的記憶體：

```
JSON body（base64，檔案的 1.33 倍）
  → 解碼 → pypdfium2 逐頁渲染成影像（預設 2 倍，A4 約 3300×4700×3 ≈ 46 MB / 頁）   ← RAM
  → [整頁方向判斷] → [UVDoc 展平] → 文字偵測 → [單行方向] → 文字辨識（每批 6 行）    ← VRAM
  → 結果 JSON（含 3 張視覺化圖，若 visualize=true）                                ← RAM
```

| 主要消耗 | 決定因素 |
|----------|----------|
| VRAM 峰值 | **送進偵測模型的影像尺寸**（官方預設不縮小大圖）、UVDoc、辨識 batch size |
| RAM 峰值 | 渲染倍率 × 頁數（整份 PDF 的頁面影像同時留在記憶體）、視覺化圖片、base64 請求本體 |
| VRAM 不回落 | Paddle 的 allocator 會快取釋放的區塊（auto_growth 策略），不還給驅動 |
| RAM 不回落 | glibc malloc 保留釋放的 heap 頁，Python / numpy 的大陣列釋放後 RSS 不降 |

## 2. 降低峰值的方法

已依效果排序。「已採用」表示已經寫進 `config/OCR.yaml` 或 compose 預設。

| 方法 | VRAM 峰值 | RAM 峰值 | 速度 | 代價 | 狀態 |
|------|-----------|----------|------|------|------|
| 偵測縮放改 `limit_type: max`、`limit_side_len: 1600` | 3945 → 1457 MiB（**-63%**） | 3.57 → 2.5 GiB | 154 → 約 20 秒 | 很小的字可能漏偵測 | 已採用 |
| 不載入 UVDoc（`use_doc_unwarping: False`） | 少一個模型與它的中間張量 | 少一份展平後的頁面影像 | 更快 | 不能處理彎曲翻拍頁 | 已採用 |
| 請求帶 `visualize: false` | — | 每頁少 3 張大圖 | 回應從數十 MB 降到 KB 級 | 沒有標註圖 | `run.sh` 已預設；其他 client 要自己帶 |
| 渲染倍率 `PADDLE_PDX_PDF_RENDER_SCALE=1.5` | 不變（偵測已限尺寸） | 2.04 → 1.75 GiB（約 -15%） | 相近 | 小字的辨識裁切變模糊 | 未採用，可在 `.env` 開 |
| 辨識 `batch_size` 6 → 2 | 小幅下降 | — | 變慢 | — | 未實測 |
| 改用 mobile 模型（`PP-OCRv6_mobile_*`） | 明顯下降 | 下降 | 更快 | 準確率較低 | 未實測，需先用自己的文件驗證準確率 |
| 大 PDF 切成每份 N 頁送出 | 不變 | 100 頁 3.82 GiB → 每份 10 頁約 2 GiB | 每頁反而更快（4.5 → 2.4 秒） | 要合併結果 | 建議做法，見併發設計 |

**RAM 峰值的另一半來自頁數**：PaddleX 服務會先把整份 PDF 的每一頁都渲染成影像放進記憶體，
才開始辨識。實測 RAM 峰值約為「1.7 GiB + 每頁 22 MiB」：1–10 頁差異不大，100 頁時到 3.82 GiB，
處理完還停在 3.3 GiB（碎片還不回去）。所以限制「單一請求的頁數」比調任何單一參數都有效，
這也是 [CONCURRENCY_DESIGN.md](CONCURRENCY_DESIGN.md) 以頁切分為核心的原因，數據在該文件 1.3 節。

PaddleX 原本用 `max_num_input_imgs`（預設 10）限制頁數，但做法是**默默只處理前 10 頁**。
`server/serve.py` 改為讀完所有頁，超過 `OCR_MAX_PAGES`（預設 100）時回 `422` 要求切分。

## 3. 改善回收：已實作的機制

`server/serve.py` 包住 PaddleX serving，在 pipeline 的 `predict` 結束時（`finally`，
成功或失敗都會執行）依序呼叫：

1. 每個 Paddle Inference predictor 的 `try_shrink_memory()`：釋放 predictor 的記憶體池
2. `gc.collect()`：回收 Python 循環參照
3. `paddle.device.cuda.empty_cache()`：把 allocator 快取的空閒 VRAM 還給驅動
4. glibc `malloc_trim(0)`：把空閒的 heap 頁還給作業系統

它跑在 PaddleX serving 的**單一 worker thread** 裡，排在推論呼叫之後，不會和下一個推論重疊。

| 實測（10 頁 A4，新設定） | 未回收 | 回收 VRAM | 再加 malloc_trim |
|--------------------------|--------|-----------|------------------|
| 處理完後 VRAM | 1457 MiB | **459 MiB** | 459 MiB |
| 處理完後 RAM | 2.01 GiB | 1.85 GiB | **1.44 GiB** |
| 第二次請求耗時 | 17.8 秒 | 20.6 秒 | 18.6 秒 |

- 回收後下個請求要重新向驅動配置記憶體，但實測耗時差異落在量測誤差內。
- 459 MiB 是模型權重與 CUDA context。閒置超過 `OCR_IDLE_UNLOAD_SECONDS` 後會卸載模型，降到約 115 MiB。FP16 啟用後常駐約 365 MiB，
  見 [PERFORMANCE.md](PERFORMANCE.md) 第 3 節。
- `OCR_RELEASE_MEMORY=0` 可關閉回收，例如需要極低延遲、而且這張卡是服務獨占時。

### 3.1 RAM 沒有回來的真正原因：PaddleX 握著上一個請求（已修正）

上表的 RAM 在頁數多時仍回不來：30 頁請求後，程序實際佔用的記憶體（cgroup `anon`）
從閒置的約 0.5 GiB 升到 2.0 GiB，放 2 分鐘也不降，**直到下一個請求結束才釋放**。
查證過程與結論：

| 假設 | 驗證 | 結果 |
|------|------|------|
| glibc 碎片（執行緒 arena） | `MALLOC_ARENA_MAX=2`、jemalloc、固定 `MALLOC_MMAP_THRESHOLD_` | 都沒有改善，排除 |
| Python 循環參照等 gc | 回應送出後再跑 `gc.collect()` + `malloc_trim` | 10 頁有效，30 頁仍是 2.0 GiB |
| 有東西還握著資料 | `/proc/<pid>/smaps`：一整塊 1284 MiB 的匿名區塊，大小相當於 30 頁影像 | **確認** |

原因在 PaddleX 的 `PipelineWrapper._worker`：它在迴圈裡用局部變數 `item`、`args`、`result`
存放請求的輸入（所有頁面影像）與結果，處理完不清掉，要等下一個請求進來覆蓋時才釋放。
`server/serve.py` 換掉這個迴圈，交出結果後立刻清掉參照，並在回應送出後再做一次 `gc` 與 `malloc_trim`。

| 30 頁 A4 請求後 2 秒的 `anon` | 閒置 | 修正前 | 只加回應後回收 | 兩者都做（現行） |
|------------------------------|------|--------|----------------|------------------|
| RAM | 0.5–0.6 GiB | 2.0 GiB | 1.5–2.0 GiB | **0.9–1.0 GiB** |

剩下約 0.3–0.4 GiB 是 Paddle 與 OpenCV 的執行緒、快取，連續送件也不再累積。

## 4. 其他可用、但沒有採用的手段

| 手段 | 說明 | 為何沒有採用 |
|------|------|--------------|
| `FLAGS_gpu_memory_limit_mb=<N>` | Paddle 的 VRAM 硬上限，超過時直接 OOM | 只能防止服務吃掉共用 GPU，不會降低需求；會把「慢」變成「失敗」。共用主機可考慮設成實測峰值 × 1.5 |
| 定期重啟容器 | 徹底清掉碎片化 | 有回收機制後已不必要；需要時可用排程 `./run.sh restart`（會中斷進行中的請求） |
| `MALLOC_ARENA_MAX=2`、jemalloc | 減少 glibc 碎片 | 實測沒有改善（見 3.1），RAM 偏高的原因不是碎片 |
| `PADDLE_PDX_SERVING_SERIAL_PIPELINE_CALLS=False` | 讓多個請求在同一程序內並行 | PaddleX 原始碼註明這是為了繞過 Paddle Inference 的 bug 才序列化，關掉有穩定性風險，而且並行會讓峰值相加 |

## 5. 容量估算

以新設定估算，一個服務程序需要：

- VRAM：常駐約 0.5 GB，處理中峰值約 1.5 GB（A4、限制偵測尺寸後與頁數關係不大）
- RAM：常駐約 0.6–1.4 GB；峰值約 1.7 GiB + 每頁 22 MiB（10 頁約 2 GiB，100 頁約 3.8 GiB）

伺服器 GPU 的實際峰值可能不同（cuDNN workspace、kernel 選擇不同），部署到目標主機後請用
[RESOURCE_USAGE.md](../reports/RESOURCE_USAGE.md) 第 4 節的方法重測。
