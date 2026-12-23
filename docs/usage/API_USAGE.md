# 使用方式：PDF / 圖片 OCR API

服務由 `server/serve.py` 提供：它就是 `paddlex --serve`，外加每個請求後的記憶體回收。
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
        "ocrImage": "base64（visualize=true 時才有）",
        "docPreprocessingImage": "…", "inputImage": "…"
      }
    ]
  }
}
```

- `ocrResults` 每頁一筆，順序與 PDF 頁序相同
- 文字在 `prunedResult.rec_texts`，與 `rec_scores`、`rec_boxes` 一一對應
- 座標以 PDF **渲染後**的像素為準（預設放大 2 倍），不是 PDF point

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
- 單一請求最多 `OCR_MAX_PAGES` 頁（預設 100）。服務會先把所有頁渲染進 RAM，頁數越多峰值越高，
  而且每頁更慢；建議 client 把大 PDF 切成每份 5–10 頁送出，數據見 [../analysis/CONCURRENCY_DESIGN.md](../analysis/CONCURRENCY_DESIGN.md) 1.3 節

## 4. 常見錯誤

| 現象 | 原因 |
|------|------|
| `422 Unprocessable Entity` | 用了 multipart 上傳，或 JSON 缺 `file` |
| `/health` 一直失敗 | 第一次啟動在下載模型；看 `./run.sh logs` |
| 請求逾時 | 頁數多；服務一次只處理一個請求（見 [../analysis/CONCURRENCY_DESIGN.md](../analysis/CONCURRENCY_DESIGN.md)），排隊時間也算在內。加大 client timeout |
| `500 Internal server error`（帶了 `useDocUnwarping: true`） | 服務沒有載入 UVDoc，見第 3 節 |
| `422`，訊息是 `PDF has N pages; at most M per request` | 超過 `OCR_MAX_PAGES`，把 PDF 切小再送，或調高上限 |
| 閒置一段時間後，第一個請求比較慢 | 模型閒置 `OCR_IDLE_UNLOAD_SECONDS` 秒（預設 600）後會卸載，要重新載入，約多 2 秒。設 `0` 可關閉 |
| 突然慢數倍 | GPU 出錯，已自動改用 CPU。`curl -s http://localhost:8866/status` 的 `lastGpuError` 有原因；GPU 恢復後會自動切回。不想降級就設 `OCR_DEVICE=gpu` |
| 結果是空陣列 | `fileType` 填錯（PDF 填成 1），或頁面是空白 / 純圖 |
