# 使用方式：PDF / 圖片 OCR API

服務由 `server/` 提供：沿用 PaddleX serving 的請求與回應格式，`/ocr` 改成逐頁處理（`ocr_api.py`），並在請求後回收記憶體。
pipeline 預設值在 `config/OCR.yaml`。預設 port `8866`（`.env` 的 `PADDLEOCR_PORT`）。

## 1. 用 run.sh（最簡單）

```bash
./run.sh status                  # 容器狀態 + /health
./run.sh test                    # 在容器內產生 2 頁測試 PDF 並 OCR，印出每頁文字
./run.sh test path/to/file.pdf   # 用自己的 PDF / 圖片，印出每頁文字
./run.sh ocr  path/to/file.pdf   # 輸出完整 JSON（文字、分數、座標）
OCR_VISUALIZE=1 ./run.sh ocr x.pdf   # 連同視覺化圖片一起輸出（回應會大很多）
./run.sh logs                    # 追蹤 log
```

- `test` / `ocr` 只需要 host 有 `curl`、`base64`、`python3`（只用標準函式庫）
- 檔案路徑以**執行指令時所在的目錄**為準，可以從任何目錄呼叫 `run.sh`

## 2. HTTP API

| 端點 | 方法 | 說明 |
|------|------|------|
| `/health` | GET | 回 `{"errorCode":0,"errorMsg":"Healthy"}` |
| `/ocr` | POST | **JSON** 請求（multipart 上傳會回 422） |

### 請求欄位

| 欄位 | 型別 | 說明 |
|------|------|------|
| `file` | string | **必填**。檔案的 base64 內容，或服務能存取的 URL |
| `fileType` | 0 / 1 | `0` = PDF，`1` = 圖片；省略時依 URL 副檔名判斷（base64 時務必填） |
| `visualize` | bool | 是否回傳視覺化圖片。服務端預設是**開**，只要文字時請帶 `false` |
| `useDocOrientationClassify` | bool | 整頁方向判斷。服務預設開 |
| `useDocUnwarping` | bool | 文件展平（UVDoc）。**服務預設沒有載入此模型，帶 `true` 會回 500**，見第 3 節 |
| `useTextlineOrientation` | bool | 單行文字方向判斷。服務預設開 |
| `textDetLimitType` | `"min"` / `"max"` | 偵測前縮放規則。服務預設 `max` |
| `textDetLimitSideLen` | int | 搭配上一欄的邊長限制。服務預設 `1600` |
| `textRecScoreThresh` | float | 低於此信心分數的行不回傳 |
| `returnWordBox` | bool | 回傳字級座標 |
| `useTextLayer` | bool | PDF 頁有可信的文字層時直接取文字，不做 OCR。服務預設開；`visualize` 或 `returnWordBox` 為 `true` 時不適用 |
| `retryLowConfidence` | bool | 低分文字太多的頁，用更高解析度重跑。服務預設開 |
| `useCache` | bool | 相同檔案、相同參數直接回傳上次的結果。服務預設開；`visualize: true` 時不快取 |

### 回應

```json
{
  "logId": "…", "errorCode": 0, "errorMsg": "Success",
  "result": {
    "dataInfo": {"type": "pdf", "numPages": 10, "pages": [{"width": 2400, "height": 800}]},
    "ocrResults": [
      {
        "prunedResult": {
          "rec_texts":  ["第一行文字", "…"],
          "rec_scores": [0.998, "…"],
          "rec_boxes":  [[x1, y1, x2, y2], "…"],
          "rec_polys":  "四點多邊形座標"
        },
        "textSource": "ocr",
        "confidence": 0.982, "lowConfidenceRatio": 0.01,
        "retried": false, "needsReview": false,
        "ocrImage": "base64（visualize=true 時才有）",
        "docPreprocessingImage": "…", "inputImage": "…"
      }
    ],
    "cached": false
  }
}
```

- `ocrResults` 每頁一筆，順序與 PDF 頁序相同
- 文字在 `prunedResult.rec_texts`，與 `rec_scores`、`rec_boxes` 一一對應
- 座標以 PDF **渲染後**的像素為準（預設放大 2 倍），不是 PDF point。重跑過的頁也已換算回同一座標

每頁另外有這些欄位：

| 欄位 | 說明 |
|------|------|
| `textSource` | `ocr`，或 `textLayer`（直接讀 PDF 的文字，`rec_scores` 固定為 1.0，沒有下面的分數） |
| `confidence` | 依字數加權的平均分數。**區分好壞頁的能力很弱**，不要單獨拿來當門檻 |
| `lowConfidenceRatio` | 分數低於 0.8 的行佔這頁字數的比例 |
| `retried` | 是否用更高解析度重跑過。結果較好才採用 |
| `needsReview` | 重跑後低分文字仍偏多，建議人工看。`false` **不保證正確**：完全漏掉的字和很有把握的錯字，分數看不出來 |

### 哪些頁會直接取文字

要全部符合，否則照常 OCR：至少 20 個字；沒有隱藏文字（掃描檔附的舊 OCR 結果）；圖片面積不超過頁面 5%；
沒有表單欄位、手寫註記或印章註解；不是滿版的向量圖；文字沒有亂碼跡象（未對應的字元、罕見漢字過多、編碼錯置、符號過多）。

兩個已知限制，介意的話帶 `"useTextLayer": false`：

- **小圖片（例如 logo）和轉成外框的字不會被讀到**
- 字型對應錯誤、但產生的仍是常見文字時，查不出來

### 快取

結果壓縮後放在記憶體，上限 `OCR_CACHE_MB`，滿了先丟最久沒用的，重啟後清空，不寫入硬碟。命中狀況看 `/status` 的 `cache`。

### curl

```bash
# 大檔不要把 base64 放在命令列，先寫成檔案
{ printf '{"fileType":0,"visualize":false,"file":"'; base64 -w0 sample.pdf; printf '"}'; } > req.json
curl -fsS -X POST http://<host>:8866/ocr -H 'Content-Type: application/json' --data-binary @req.json
```

### Python

```python
import base64, requests

with open("sample.pdf", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

resp = requests.post(
    "http://<host>:8866/ocr",
    json={
        "file": b64,
        "fileType": 0,
        "visualize": False,
        # 偵測尺寸等參數已有服務端預設（config/OCR.yaml），需要時才逐請求覆寫，例如：
        # "textDetLimitSideLen": 2400,
    },
    timeout=900,
).json()

assert resp["errorCode"] == 0, resp["errorMsg"]
for i, page in enumerate(resp["result"]["ocrResults"], 1):
    print(f"--- page {i}")
    print("\n".join(page["prunedResult"]["rec_texts"]))
```

## 3. 服務端預設與效能

實測數據見 [../reports/RESOURCE_USAGE.md](../reports/RESOURCE_USAGE.md)，原理見
[../analysis/MEMORY_TUNING.md](../analysis/MEMORY_TUNING.md)。

`config/OCR.yaml` 相對 PaddleX 官方預設改了兩處：

| 設定 | 官方預設 | 本服務 | 原因 |
|------|----------|--------|------|
| 文字偵測縮放 | `limit_type: min`、`limit_side_len: 64`（大圖不縮小） | `max`、`1600` | 10 頁 A4：154 秒 → 約 20 秒，VRAM 峰值 3.9 GB → 1.5 GB |
| 文件展平 UVDoc | 載入且預設開啟 | 不載入 | 最慢、最吃記憶體，只對手機翻拍的彎曲頁面有用 |

- 改設定：編輯 `config/OCR.yaml` 後 `./run.sh restart`，不需要重建 image（compose 有掛載 `./config`）
- 需要展平：把 `use_doc_unwarping` 改成 `True` 後 restart，請求才可以帶 `useDocUnwarping: true`
- 很小的字（註腳）漏偵測：調高 `limit_side_len`（2000–2560），或單一請求帶 `textDetLimitSideLen`
- 想回到官方原始行為：`.env` 設 `OCR_PIPELINE_CONFIG=OCR`
- 只要文字時一律帶 `"visualize": false`：每頁會少 3 張 base64 圖片（10 頁約 28 MB）
- 單一請求最多 `OCR_MAX_PAGES` 頁（預設 100）。RAM 不再隨頁數明顯增加，
  但服務一次只處理一個請求，大檔會擋住後面的人；仍建議 client 把大 PDF 切成每份 5–10 頁送出

## 4. 常見錯誤

| 現象 | 原因 |
|------|------|
| `422 Unprocessable Entity` | 用了 multipart 上傳，或 JSON 缺 `file` |
| `/health` 一直失敗 | 第一次啟動在下載模型；看 `./run.sh logs` |
| 請求逾時 | 頁數多；服務一次只處理一個請求（見 [../analysis/CONCURRENCY_DESIGN.md](../analysis/CONCURRENCY_DESIGN.md)），排隊時間也算在內。加大 client timeout |
| `500 Internal server error`（帶了 `useDocUnwarping: true`） | 服務沒有載入 UVDoc，見第 3 節 |
| `422`，訊息是 `PDF has N pages; at most M per request` | 超過 `OCR_MAX_PAGES`，把 PDF 切小再送，或調高上限 |
| 閒置一段時間後，第一個請求比較慢 | 模型閒置 `OCR_IDLE_UNLOAD_SECONDS` 秒（預設 600）後會卸載，要重新載入，約多 2 秒。設 `0` 可關閉 |
| 突然慢數倍 | GPU 出錯，已自動改用 CPU。`curl -s http://localhost:8866/status` 的 `lastGpuError` 有原因；GPU 恢復後會自動切回 |
| `422`，訊息是 `Page N cannot be read` | 那一頁損壞，無法渲染 |
| 結果是空陣列 | `fileType` 填錯（PDF 填成 1），或頁面是空白 / 純圖 |
