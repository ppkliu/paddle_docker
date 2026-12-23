# 技術報告：優化手法、問題根因與後續工作

> 日期：2026-12-23。這份文件彙整整個調校過程的結論，讀者是要維護或繼續改進這個服務的工程師。
> 完整數據與推導在各節連結的文件裡。
> 測試環境是 4 GB 筆電 GPU、12 執行緒筆電 CPU、8 GB RAM 的 WSL2。**絕對秒數不能套用到伺服器，請看相對差異。**

## 1. 成果

| 項目 | 一開始 | 現在 |
|------|--------|------|
| 10 頁密集 A4（HTTP API） | 154 秒 | 約 10 秒 |
| VRAM 峰值（整張卡） | 3945 MiB | 643 MiB |
| 處理完後的 VRAM | 1457 MiB（偵測尺寸已縮小、尚未回收） | 365 MiB；閒置 10 分鐘後約 115 MiB |
| 30 頁請求後的閒置 RAM | 2.0 GiB | 0.7–1.0 GiB |
| image 大小 | 10.5 GB | 5.7 GB |
| 超過 10 頁的 PDF | 後面的頁默默消失 | 全部處理，超過 100 頁明確回 `422` |
| 沒有 GPU 或 GPU 出錯 | 無法啟動，或請求失敗 | 自動改用 CPU，恢復後自動回到 GPU |
| 中文字元錯誤率（測試集 1358 字） | 0.07% | 0.07% |

## 2. 優化手法

依效果排序。「開關」是 `.env` 變數或設定檔，改完執行 `./run.sh restart`。

| 手法 | 效果 | 代價 | 開關 |
|------|------|------|------|
| 縮小偵測輸入：最長邊 1600，不載入 UVDoc 展平 | 10 頁 154 → 約 19 秒，VRAM 峰值 3945 → 1457 MiB | 很小的字可能漏偵測；不能展平翻拍的彎曲頁面 | `config/OCR.yaml` |
| 偵測與辨識改用 FP16 | pipeline 快約 1.27 倍，VRAM 下降 | 分數最多差 0.017；測試資料中有一個括號不同（變成正確的） | `OCR_PRECISION` |
| 辨識結果在 GPU 上取最大值 | pipeline 快約 1.15 倍；與 FP16 合計約 1.57 倍 | 依賴 PaddleX 內部結構；結構改變時會警告並退回原始做法 | `OCR_DEVICE_ARGMAX` |
| 每個請求後歸還 VRAM 與 RAM | 處理完後 VRAM 1457 → 459 MiB（FP32） | 耗時差異在量測誤差內 | `OCR_RELEASE_MEMORY` |
| 處理完立刻放掉請求資料 | 30 頁後閒置 RAM 2.0 → 約 1.0 GiB 以下 | 無 | 固定開啟 |
| 閒置時卸載模型 | VRAM 降到約 115 MiB | 下一個請求多 2–3 秒；RAM 不會降 | `OCR_IDLE_UNLOAD_SECONDS` |
| 不裝重複的 CUDA 函式庫，刪掉用不到的 | image 10.5 → 5.7 GB | 換模型時若缺函式庫，要關掉瘦身重建 | `PRUNE_UNUSED_LIBS` |
| `visualize: false` | 10 頁少傳約 28 MB | 沒有標示框的圖片 | 請求參數 |

詳見 [PERFORMANCE.md](PERFORMANCE.md)（速度、image）與 [MEMORY_TUNING.md](MEMORY_TUNING.md)（記憶體）。

## 3. 同一個 image 支援 GPU 與 CPU

### 3.1 為什麼不需要兩個 image

GPU 版 Paddle 本來就能在 CPU 上推論，唯一的障礙是它一載入就要找驅動提供的 `libcuda.so.1`，沒有 GPU 的主機上沒有這個檔案。
image 內放了 NVIDIA 官方的 stub（約 70 KB 的空殼函式庫），只在 CPU 模式才加進 `LD_LIBRARY_PATH`，所以不會蓋掉真正的驅動。

### 3.2 自動降級

`OCR_DEVICE=auto`（預設）時，每一層各自處理它看得到的故障：

| 時機 | 故障 | 處理 | 會自動回到 GPU 嗎 |
|------|------|------|------------------|
| 建立容器（`run.sh`） | 沒有 `nvidia-smi`、沒裝 nvidia-container-toolkit | 疊加 `docker-compose.cpu.yml` 後啟動 | 否，修好後 `./run.sh restart` |
| 容器啟動（`select-gpu.sh`） | 看不到 GPU；驅動與 CUDA 不合 | 在獨立程序裡實際跑一次矩陣乘法與卷積，失敗就用 CPU | 否，修好後 `./run.sh restart` |
| 載入模型（`serve.py`） | VRAM 不足、CUDA 錯誤 | 改在 CPU 載入 | **是** |
| 處理請求（`serve.py`） | VRAM 不足、CUDA / cuDNN 錯誤 | **從出錯那頁改用 CPU 接著做**，client 仍拿到完整結果 | **是** |

設計重點：

- **只有 `auto` 與 `cpu` 兩種模式**，沒有「只准用 GPU」。GPU 不能用時服務仍可用，代價是變慢，所以要監控 `/status`
- **啟動測試放在獨立程序**：驅動不合時 Paddle 可能直接中止程序，Python 攔不到，在服務內測試會讓容器反覆重啟
- **重試間隔會加倍**：降級後 60 秒（`OCR_GPU_RETRY_SECONDS`）再試 GPU，連續失敗就加倍，最長 30 分鐘；GPU 成功一次後恢復成 60 秒。
  重試發生在下一個請求進來時，沒有請求就不會佔用 GPU
- **只有 GPU 的錯才降級**：判斷時只看錯誤訊息本體，不看 C++ 堆疊。堆疊裡的函式名稱本身就含有 `cudnn`、`GPU`，
  連同堆疊一起比對會把一般的輸入錯誤誤判成 GPU 故障（測試時實際發現）
- **不會默默變慢**：降級時記警告，`GET /status` 顯示目前裝置與原因

```bash
curl -s http://localhost:8866/status
# {"device":"cpu","fallbackActive":true,"fallbackCount":1,"lastGpuError":"MemoryError: Out of memory ...","modelsLoaded":true}
```

`/health` 在降級期間仍回報正常，因為服務確實可用。**監控請看 `/status` 的 `fallbackActive`**。

### 3.3 驗證結果

| 情境 | 結果 |
|------|------|
| 限制 VRAM 為 330 MiB，處理中 OOM（`auto`） | 請求在 CPU 完成，回 `200`；第一次 24.5 秒（含失敗、載入 CPU 模型），之後 8.1 秒 |
| 佔滿 VRAM → 釋放 | 第一次重試仍失敗、留在 CPU；釋放後回到 GPU。三種狀態的辨識文字完全相同 |
| 驅動損壞（`nvidia-smi` 正常但 CUDA 不能用） | 啟動時改用 CPU，`/status` 顯示原因 |
| Docker 沒有 nvidia runtime（以假的 `docker` 指令模擬） | 改用 CPU 設定啟動 |
| GPU 正常時 | CER 0.07%，與之前相同 |

單元測試：`tests/server/test_fallback.py`（9 項，不需要 GPU 與模型）。

### 3.4 限制

- **CPU 約慢 10 倍**：大檔在 CPU 重跑可能超過 client 的逾時時間。服務一次只處理一個請求，後面的請求也會跟著等
- **GPU 卡住不回應時不會降級**，只有回報錯誤才會
- 執行中若 Paddle 直接讓程序中止，那個請求會失敗；容器重啟後由啟動測試決定用哪個裝置
- GPU 硬體錯誤或驅動重置後，同一個程序可能無法再使用 CUDA，重試會一直失敗，要重啟容器（推論，未實測）
- WSL2 的 VRAM 不足時會先借用系統記憶體，只會變慢（實測約慢 5 倍），不會報錯，所以不會觸發降級

## 4. 找出的問題與根因

### 4.1 會讓服務不能用或結果錯誤

| 問題 | 根因 | 處理 |
|------|------|------|
| 原始 image 建不起來、服務起不來 | base image tag 不存在；Ubuntu 24.04 的 pip 拒絕裝進系統環境；`paddleocr --serve` 不存在；缺 serving 套件 | 重寫 Dockerfile，改用 PaddleX serving |
| **PDF 超過 10 頁時，後面的頁默默消失** | PaddleX 的 `max_num_input_imgs` 預設 10，截斷時不報錯 | `OCR_MAX_PAGES=100`，超過回 `422` |
| 關不掉模型來源檢查 | PaddleX 把任何非空字串（包括 `False`）都當成 true | 關閉時留空 |
| 沒有 GPU 的主機無法啟動 | 載入 Paddle 時就需要 `libcuda.so.1` | 第 3.1 節的 stub |

### 4.2 速度與記憶體

| 問題 | 根因 | 處理 |
|------|------|------|
| 10 頁要 154 秒、VRAM 近 4 GB | 偵測預設 `min / 64`，等於大圖完全不縮小 | 改為 `max / 1600` |
| 辨識佔了近六成時間 | 每個時間步輸出 18,710 個字的機率，10 頁共 3 GB 全搬回 CPU，只為了找最大值 | 在 GPU 上取最大值 |
| 請求結束後 RAM 停在 2.0 GiB | PaddleX 的 worker 迴圈用局部變數握著上一個請求的影像，直到下一個請求才放掉 | 換掉迴圈，交出結果後立刻清掉 |
| 頁數越多，RAM 峰值越高 | PDF 先整份渲染進 RAM 才開始辨識，100 頁達 3.82 GiB | 已改成逐頁渲染，40 頁峰值 2592 → 1561 MiB |
| image 10.5 GB | base image 與 pip 各裝一份 CUDA 函式庫，另有用不到的函式庫 | 換 base、刪除未用函式庫 |
| 一個大檔擋住所有人 | 單一 worker 依序處理（PaddleX 刻意如此，用來避開 Paddle 的 bug） | 呼叫端用 `pages` 分批；公平排程仍需要佇列 |
| 服務卡死，`/health` 卻正常 | Paddle 遇到致命的 CUDA 錯誤會 abort，但服務是容器的 PID 1，收不到這個訊號 | compose 加 `init: true`，程序結束後自動重啟 |
| 忙碌時客戶端看到「連線中斷」，不是 429 | 沒讀完請求內容就回應並關閉連線 | 先讀掉並丟棄內容，再回應 |

## 5. 查證後排除的假設

列在這裡，避免以後重複嘗試。

| 假設 | 實測結果 |
|------|---------|
| RAM 不降是 glibc 記憶體碎片 | `MALLOC_ARENA_MAX`、jemalloc、mmap 門檻都沒有改善，真正原因是 PaddleX 握著資料 |
| 關掉方向分類可省 13% | 模型時間合計約 3%，還會失去方向校正 |
| 加大辨識 batch 會更快 | 6 → 16 沒有差別，個別文字反而改變 |
| FP16 一定要搭配 TensorRT | Paddle 原生支援 |
| 卸載模型能降低 RAM | 不會。剩下的是 Paddle 與 CUDA 函式庫本身 |
| 用 Rust 改寫能大幅加速 | 可改寫的 CPU 部分只佔約 17%，理論上限約 1.2 倍（推估，沒有實作）。GPU 更快時佔比會上升，見 [NATIVE_REWRITE.md](NATIVE_REWRITE.md) |

## 6. 後續工作

| 優先 | 工作 | 原因 | 完成標準 |
|------|------|------|---------|
| 1 | 在正式 GPU 主機部署並重測 | 所有數據都來自筆電 GPU | 依 [QUALITY_PERF_TESTING.md](../usage/QUALITY_PERF_TESTING.md) 測試，更新 [RESOURCE_USAGE.md](../reports/RESOURCE_USAGE.md) |
| 1 | 用自己的業務文件評估 | 公開測試集（46 頁）不能代表實際業務 | `data/zh-real/` 有數十頁含標準答案的文件，訂出可接受的 CER |
| 1 | 設定 `OCR_API_KEY`，對外時加 TLS | 金鑰驗證已實作，但預設關閉；HTTP 傳輸沒有加密 | 不帶金鑰回 401；跨網段時經過 HTTPS 反向代理 |
| 2 | 設定 `OCR_ALERT_WEBHOOK` | 降級後服務仍正常，只是慢，沒有通知就不會發現 | 改用 CPU 時收到通知 |
| 2 | 佇列與 Gateway（呼叫端自己有佇列時不需要） | 大檔擋住小檔、沒有進度與公平排程 | [CONCURRENCY_DESIGN.md](CONCURRENCY_DESIGN.md) 第 8 節 |
| 2 | 在真的沒有 GPU 的主機上測試 | 目前只在有 GPU 的機器上模擬 | `auto` 能啟動並完成辨識 |
| 3 | 決定要不要用 small 模型 | 約再快 2.3 倍，但準確率需要真實文件佐證 | 真實文件的 CER 差異可接受 |
| 3 | CI | 目前靠手動執行 lint 與測試 | 每次 push 自動跑 ruff、shellcheck、單元測試 |

**升級 PaddleX 或 Paddle 時**：`server/` 依賴 PaddleX 內部結構（worker 迴圈、辨識後處理、`/ocr` 路由與回應格式）與 Paddle 的錯誤訊息格式。
升級後要看啟動 log 有沒有 `WARNING`，並重跑單元測試與 `eval_ocr.py`。
