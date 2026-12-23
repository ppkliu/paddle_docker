# 資源用量與效能實測

> **2026-12-23 更新**：服務已改成逐頁渲染，RAM 峰值不再隨頁數增加，本文「每頁 22 MiB」的數字是改動前的。現況見 [PERFORMANCE.md](../analysis/PERFORMANCE.md) 1.6 節。

> 量測日期：2026-12-22
> 測試機：4 GB VRAM 的筆電級 GPU（WSL2，Docker Desktop 分配約 7.8 GB RAM）
> 版本：PaddleOCR 3.8.0 / PaddlePaddle 3.2.2（cu126）/ CUDA 12.6.3，預設 OCR pipeline（PP-OCRv6 medium）

第 1–3 節是 PaddleX **官方預設**設定下的首次量測；第 5 節是改用 `config/OCR.yaml`
與記憶體回收後的 A/B 對照，**以第 5 節為準**。

這台 GPU 遠比一般伺服器 GPU 弱，**絕對秒數只能當下限參考**；比例（調參前後的差距）才有參考價值。
到目標主機後請用相同方法重測，並更新本文件。

## 1. 磁碟

| 項目 | 大小 |
|------|------|
| image `paddleocr:latest` | 約 5.7 GB（2026-12-23 瘦身前 10.5 GB，見 [../analysis/PERFORMANCE.md](../analysis/PERFORMANCE.md)） |
| 模型快取 `./models`（5 個模型） | 約 200 MB |

模型：`PP-LCNet_x1_0_doc_ori`、`UVDoc`、`PP-LCNet_x1_0_textline_ori`、`PP-OCRv6_medium_det`、`PP-OCRv6_medium_rec`

## 2. 記憶體

| 狀態 | 系統 RAM（容器） | VRAM |
|------|------------------|------|
| 啟動完成、尚未處理請求 | 約 1.4 GB | `nvidia-smi` 顯示 0 MiB（第一次推論時才配置） |
| 2 頁小圖 PDF 處理後 | 約 1.4 GB | 約 1.4 GB |
| 10 頁 A4 PDF，預設參數 | 峰值約 2.4 GB | 約 3.9 GB（已接近 4 GB 上限） |
| 10 頁 A4 PDF，限制偵測尺寸 | 約 1.4 GB | 約 3.7 GB（接在前幾次測試之後量，含先前未歸還的峰值；單獨用量未量） |

- Paddle 預設採用「按需增長」配置 VRAM，**處理完不會歸還**，所以 VRAM 會停在歷史峰值附近。
  在共用主機上，要以峰值來估算這張卡還剩多少空間。
- 大頁面、多頁 PDF 會推高峰值。VRAM 小於 4 GB 的卡建議一律限制偵測尺寸（見下節）。

## 3. 處理速度

測試檔：10 頁 A4 PDF，每頁 30 行英數文字（共 300 行）。每種設定的結果都是 300 行全對。

| 參數 | 耗時 | 平均每頁 |
|------|------|----------|
| 預設（全部前處理開啟、`visualize` 開） | 297 秒 | 約 30 秒 |
| 只關 `useDocUnwarping` | 161 秒 | 約 16 秒 |
| 三種前處理全關 | 208 秒 | 約 21 秒 |
| 前處理全關 + `textDetLimitType=max`、`textDetLimitSideLen=1600` | **38 秒**（重跑一次也是 38 秒） | **約 3.8 秒** |
| 2 頁、每頁 1 行的小圖（預設參數，已暖機） | 2.6 秒 | 約 1.3 秒 |

- 測試期間 GPU 利用率平均約 38%，確實在用 GPU；第一次請求另有約 25 秒暖機。
- 「只關展平」比「全關」快，屬於量測誤差範圍（請求間的暖機與快取差異），
  結論是：**限制偵測尺寸才是主要因素**，單獨關閉前處理的效果有限。
- 回應大小：預設 `visualize` 開啟，每頁附 3 張 base64 圖片，10 頁約 28 MB。
  只需要文字時請帶 `"visualize": false`。

## 4. 量測方法（可重現）

```bash
# 容器 RAM
docker stats --no-stream paddleocr
# VRAM（WSL 下 nvidia-smi 看不到個別容器的程序，只能看整張卡）
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
# 處理時間
time ./run.sh test path/to/file.pdf
```

參數對照測試可在容器內用 Python 直接打 `http://localhost:8866/ocr`，
請求格式見 [../usage/API_USAGE.md](../usage/API_USAGE.md)。

## 5. 調校前後 A/B 對照（現行設定）

每種情境都用**全新容器**，連續送同一份 10 頁 A4 PDF 兩次，全部請求都帶 `visualize: false`。
VRAM 是整張卡的用量（測試前為 0）；「處理後」是第二個請求結束 3 秒後量到的值。

| 情境 | VRAM 啟動 / 峰值 / 處理後 (MiB) | RAM 啟動 / 峰值 / 處理後 | 第 1 次 / 第 2 次 | 辨識行數 |
|------|------------------------------|--------------------------|-------------------|----------|
| S1 官方預設 pipeline、不回收 | 271 / 3945 / 3945 | 0.59 / 3.57 / 2.16 GiB | 154.3 / 146.6 秒 | 296 / 300 |
| S2 `config/OCR.yaml`、不回收 | 241 / 1457 / 1457 | 0.90 / 2.55 / 2.01 GiB | 22.5 / 17.8 秒 | 300 |
| S3 S2 + 回收 VRAM | 241 / 1457 / **459** | 0.87 / 2.37 / 1.85 GiB | 17.6 / 20.6 秒 | 300 |
| S4 S3 + `malloc_trim`（**現行預設**） | 241 / 1457 / **459** | 0.58 / 2.04 / **1.44 GiB** | 18.6 / 18.6 秒 | 300 |
| S5 S4 + `PADDLE_PDX_PDF_RENDER_SCALE=1.5` | 241 / 1459 / 459 | 0.59 / **1.75** / 1.33 GiB | 26.4 / 16.8 秒 | 300 |

重點：

- 偵測尺寸限制是最大的單一因素：VRAM 峰值 -63%，速度快約 7 倍；官方預設反而漏了 4 行
- 回收讓處理後的 VRAM 從 1457 回到 459 MiB（只剩模型與 CUDA context），延遲沒有可見的影響
- `malloc_trim` 讓處理後的 RAM 再降約 0.4 GiB
- 渲染倍率 1.5 再降約 15% 的 RAM 峰值；本測試檔是大字，沒有反映小字的準確率損失，所以沒有設為預設
- 「第 1 次」包含暖機，同一情境內的秒數差異屬於量測誤差範圍
- 原理與其他可調手段見 [../analysis/MEMORY_TUNING.md](../analysis/MEMORY_TUNING.md)

## 6. 單一請求頁數對記憶體與速度的影響（現行設定）

同一份 A4 測試頁複製成 1 / 2 / 5 / 10 / 100 頁，每種都用剛重啟的容器送一次，`visualize: false`。
RAM 是容器用量（含第一次請求的暖機），量測雜訊約 ±0.2 GiB。

| 頁數 | RAM 峰值 | 處理完後 RAM | 處理時間 | 每頁秒數 |
|------|---------|-------------|---------|---------|
| 1 | 1.45 GiB | 1.41 GiB | 3.8 s | 3.8 |
| 2 | 1.78 GiB | 1.60 GiB | 8.2 s | 4.1 |
| 5 | 1.62 GiB | 1.41 GiB | 14.3 s | 2.9 |
| 10 | 1.87–2.09 GiB | 1.64–1.84 GiB | 23–25 s | 2.4 |
| 100 | 3.82 GiB | 3.30 GiB | 450 s | 4.5 |

- RAM 峰值約為 1.7 GiB + 每頁 22 MiB；100 頁的請求處理完後 RAM 也降不回來。
  原因是 PaddleX 握著上一個請求的資料，已修正，見 [../analysis/MEMORY_TUNING.md](../analysis/MEMORY_TUNING.md) 3.1 節（此表是修正前量的）
- 每頁速度在 5–10 頁最好，100 頁反而變慢
- 量測時發現 PaddleX 服務預設只處理前 10 頁（12 頁的 PDF 回 10 頁、`errorCode: 0`），已由 `OCR_MAX_PAGES` 修正
- 對佇列設計的影響見 [../analysis/CONCURRENCY_DESIGN.md](../analysis/CONCURRENCY_DESIGN.md)
