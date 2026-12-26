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

| `pages` | string | 只處理這些頁，例如 `"1-5,8,10-"`（頁碼從 1 開始，`10-` 表示到最後一頁）。省略時處理全部 |
| `mergeLines` | bool | 另外回傳合併好的段落（`paragraphs`），預設 `false` |
| `layout` | bool | 版面與表格辨識，另外回傳 `markdown` 與 `blocks`，預設 `false`。服務需要 `OCR_LAYOUT=1`（預設） |
| `returnImages` | bool | 搭配 `layout`：在 `markdown` 保留圖片，並另外回傳 `images`，預設 `false` |

有設定 `OCR_API_KEY` 時，`/ocr` 要帶標頭 `Authorization: Bearer <key>`。`run.sh` 會讀 `.env`；
`eval_ocr.py` 與 `bench.py` 讀環境變數，請先 `export OCR_API_KEY=...`。

### 回應

```json
{
  "logId": "…", "errorCode": 0, "errorMsg": "Success",
  "result": {
    "dataInfo": {"type": "pdf", "numPages": 10, "pages": [{"width": 2400, "height": 800}]},
    "ocrResults": [
      {
        "page": 1,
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
    "totalPages": 10,
    "cached": false
  }
}
```

- `ocrResults` 每頁一筆，順序與 PDF 頁序相同。`totalPages` 是整份檔案的頁數；`dataInfo` 只含有處理的頁
- 文字在 `prunedResult.rec_texts`，與 `rec_scores`、`rec_boxes` 一一對應
- 座標以 PDF **渲染後**的像素為準（預設放大 2 倍），不是 PDF point。重跑過的頁也已換算回同一座標

每頁另外有這些欄位：

| 欄位 | 說明 |
|------|------|
| `page` | 在原檔中的頁碼，從 1 開始 |
| `textSource` | `ocr`；`textLayer`（直接讀 PDF 的文字，`rec_scores` 固定為 1.0，沒有下面的分數）；`mixed`（以 PDF 的文字為準，圖裡的字由 OCR 補上，來自 PDF 的行分數是 1.0） |
| `confidence` | 依字數加權的平均分數。**區分好壞頁的能力很弱**，不要單獨拿來當門檻 |
| `lowConfidenceRatio` | 分數低於 0.8 的行佔這頁字數的比例 |
| `retried` | 是否用更高解析度重跑過。結果較好才採用 |
| `needsReview` | 重跑後低分文字仍偏多，建議人工看。`false` **不保證正確**：完全漏掉的字和很有把握的錯字，分數看不出來 |

| `paragraphs` | 段落陣列（`mergeLines: true` 時） |
| `markdown`、`blocks` | 見「版面與表格」（`layout: true` 時） |

### 大檔：非同步工作（`/jobs`）

檔案只上傳一次，先拿到編號，之後查進度、取結果。檔案直接寫到磁碟，不經過 base64，也不佔 RAM。

| 呼叫 | 作用 |
|------|------|
| `POST /jobs?fileType=0&layout=true` | 本體就是檔案，參數與 `/ocr` 相同但放在網址。回 `202` 與 `jobId` |
| `GET /jobs/{id}` | 狀態（`queued`、`running`、`done`、`failed`）、`pages`、`pagesDone`、`failedPages` |
| `GET /jobs/{id}/result?from=1&limit=50` | 已完成的頁，格式與 `/ocr` 的 `ocrResults` 相同。**不必等全部完成** |
| `DELETE /jobs/{id}` | 取消或刪除 |

```bash
H="Authorization: Bearer <key>"
curl -s -H "$H" -T big.pdf -X POST "http://<host>:8866/jobs?fileType=0&layout=true"
curl -s -H "$H" http://<host>:8866/jobs/<jobId>
```

```python
import time, requests

URL, HEADERS = "http://<host>:8866/jobs", {"Authorization": "Bearer <key>"}

def call(method, url, **kw):
    r = requests.request(method, url, headers=HEADERS, timeout=900, **kw).json()
    if r["errorCode"]:
        raise RuntimeError(r["errorMsg"])
    return r["result"]

with open("big.pdf", "rb") as f:                       # 串流上傳，不會整份讀進記憶體
    job = call("POST", URL, params={"fileType": 0, "layout": "true"}, data=f)["jobId"]

pages, start = [], 1
while start:
    result = call("GET", f"{URL}/{job}/result", params={"from": start})
    pages += result["ocrResults"]
    start = result.get("next")                         # 沒有 next = 不會再有新的頁
    if start and not result["ocrResults"]:
        time.sleep(2)
call("DELETE", f"{URL}/{job}")
```

- 每次處理 4 頁就輪到下一個工作，`/ocr` 的小請求也能插進來。大檔進行中，1 頁的請求由 0.7 秒變 2.6 秒
- **服務重啟會從中斷的頁繼續**。壞掉的頁只跳過那一頁，原因寫在 `failedPages`
- 原檔在工作結束時就刪除；結果保留 `OCR_JOBS_KEEP_HOURS`（預設 24）小時
- 不能用 `file`（網址）、`visualize`、`logId`、`useCache`；填了會回 `422`
- 拒收時：`413` 檔案太大、`422` 檔案或參數錯誤、`429` 未完成的工作太多、`507` 磁碟空間不足
- 上限與開關見 `.env.example` 的 `OCR_JOBS*`。`OCR_MAX_FILE_MB`、`OCR_MAX_PAGES` 只管 `/ocr`

### 用 `/ocr` 分批處理

建議用上面的 `/jobs`。關閉 `/jobs`、或一定要同步取得結果時，才用 `pages` 每次處理 5–10 頁。
每一批都要重送整份檔案；檔案很大時，改用 URL 讓服務自己下載。

```python
import base64, time, requests

URL, HEADERS = "http://<host>:8866/ocr", {"Authorization": "Bearer <key>"}

def ocr(file, **options):
    while True:
        r = requests.post(URL, json={"file": file, "fileType": 0, "visualize": False, **options},
                          headers=HEADERS, timeout=900)
        if r.status_code != 429:          # 忙碌：等一下再送
            break
        time.sleep(int(r.headers.get("Retry-After", 10)))
    body = r.json()
    if body["errorCode"]:
        raise RuntimeError(body["errorMsg"])
    return body["result"]

with open("big.pdf", "rb") as f:
    data = base64.b64encode(f.read()).decode()

pages, total, start, size = [], None, 1, 10
while total is None or start <= total:
    last = start + size - 1 if total is None else min(start + size - 1, total)
    result = ocr(data, pages=f"{start}-{last}")
    pages += result["ocrResults"]
    total, start = result["totalPages"], last + 1
```

範圍的結尾可以超過最後一頁；開頭超過最後一頁則回 `422`。

### 段落（`mergeLines`）

依文字行的位置判斷哪些行屬於同一段，適合拿去做檢索切塊。`prunedResult` 不變，`paragraphs` 是另外加的。

- 在 OmniDocBench 的 1355 頁標註資料上，同一段的行有 89% 接在一起，接起來的行有 98% 確實同段。
  報紙、雜誌較好；**考卷較差**（召回率 46–55%）。這是用標註的行座標測的，不含 OCR 本身的誤差
- 不會重排多欄的順序，也不處理表格：寬度不到行高 8 倍的行不合併，避免把表格的一整欄接在一起。需要表格時用 `layout`

### 版面與表格（`layout`）

使用 PP-StructureV3，辨識文字的模型與 `/ocr` 相同。服務需要 `OCR_LAYOUT=1`（預設）；舊的 `.env` 寫著 `0` 時，改成 `1` 再 `./run.sh restart`。

| 欄位 | 說明 |
|------|------|
| `markdown` | 整頁的 markdown，依閱讀順序；標題用 `#`，表格是 HTML（含合併儲存格）。預設不含圖片 |
| `blocks` | 每個區塊的 `type`（`text`、`doc_title`、`table`…）、`text`、`box` |
| `images` | `returnImages: true` 時才有：`{markdown 裡的路徑: base64 的 JPEG}`，沒有圖片時是 `{}` |

- **有完整框線的表格**：直接從影像找出框線與合併儲存格，再把文字放進所在的格子，通常不會錯列或掉字
- **沒有框線、或只畫部分框線的表格**：由模型推測結構。簡單的可用，**多層表頭的財務報表會錯位**，也可能掉字。金額一定要核對
- `markdown` 不含頁首、頁尾、頁碼，也不含圖片裡的字；`prunedResult` 仍有全部文字
- **圖片**是從頁面影像（PDF 約 144 dpi）裁下來的，含向量圖表與獨立公式，不是 PDF 內嵌的原檔。
  `markdown` 以 `![](imgs/….jpg)` 引用。路徑只在同一頁內不重複，**合併多頁時要加上頁碼**
- **PDF 頁有可信的文字層時，文字直接取自 PDF**，模型只判斷版面與表格結構（`textSource` 為 `textLayer`），文字不會有辨識錯誤。
  有大圖或印章的頁以文字層為準，再由 OCR 補上圖裡的字（`mixed`）。條件見「哪些頁會直接取文字」；橫躺的頁、`visualize` 或 `returnWordBox` 為 `true` 時改用 OCR。帶 `"useTextLayer": false` 可以關閉
- 每頁約 1.5–5 秒，直接取文字的頁約 0.6–3 秒。第一次使用要下載約 850 MB 模型並載入（載入約 10–20 秒）
- 兩組模型都載入時，整張卡的 VRAM 約 1.8 GB。載入前可用 VRAM 不到 1.6 GB 時，這個功能改用 CPU，一般 OCR 不受影響
- 不會低分重跑；不含公式、印章與圖表辨識
- 離線主機要先在能連網的機器用過一次 `layout: true`，再複製 `./models`

### 支援的輸出格式

| 格式 | 取得方式 |
|------|---------|
| JSON：文字、信心分數、每行外框 | 預設；`returnWordBox: true` 再加上每個字的外框 |
| 純文字段落 | `mergeLines: true` 的 `paragraphs` |
| Markdown，表格是 HTML（保留合併儲存格） | `layout: true` 的 `markdown` |
| 版面區塊（種類、位置、內容） | `layout: true` 的 `blocks` |
| 內文圖片（JPEG，base64） | `layout: true` 加 `returnImages: true` |
| 標示辨識結果的圖片 | `visualize: true` |

模型套件本身還能輸出 Word、Excel（表格）、HTML、LaTeX，但**本服務目前沒有提供**。
可搜尋的 PDF 也還沒有，評估見 [SEARCHABLE_PDF.md](../analysis/SEARCHABLE_PDF.md)。

### 哪些頁會直接取文字

先看文字層能不能信：至少 20 個字；沒有隱藏文字（掃描檔附的舊 OCR 結果）；
沒有亂碼跡象（未對應的字元、罕見漢字過多、編碼錯置、符號過多）。不能信就整頁 OCR（`ocr`）。

再看頁面上會不會有文字層以外的字：圖片超過頁面 5%、表單欄位、手寫註記或印章註解、大量向量線條。

- **沒有** → 直接取文字，不做 OCR（`textLayer`）
- **有** → 兩者都做（`mixed`）：位置用 OCR 的，文字用文字層的；OCR 漏掉的行（例如被印章壓住的字）補回來，
  只有 OCR 讀到的字（圖裡的字）保留。兩邊內容對不起來時不採用文字層。速度與整頁 OCR 相同

已知限制，介意的話帶 `"useTextLayer": false`：

- `textLayer` 的頁：**小圖片（例如 logo）和轉成外框的字不會被讀到**；字型對應錯誤、但產生的仍是常見文字時，查不出來
- `mixed` 的頁：被不透明圖片蓋住、頁面上看不到的字，如果那張圖本身有花紋，仍可能被輸出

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
  但服務一次只處理一個請求，大檔會擋住後面的人；仍建議用 `pages` 每次處理 5–10 頁

## 4. 常見錯誤

| 現象 | 原因 |
|------|------|
| `422 Unprocessable Entity` | 用了 multipart 上傳，或 JSON 缺 `file` |
| `/health` 一直失敗 | 第一次啟動在下載模型；看 `./run.sh logs` |
| 請求逾時 | 頁數多；服務一次只處理一個請求（見 [../analysis/CONCURRENCY_DESIGN.md](../analysis/CONCURRENCY_DESIGN.md)），排隊時間也算在內。改用 `/jobs`，或加大 client timeout |
| `500 Internal server error`（帶了 `useDocUnwarping: true`） | 服務沒有載入 UVDoc，見第 3 節 |
| `422`，訊息是 `PDF has N pages, X requested; at most M per request` | 超過 `OCR_MAX_PAGES`，用 `pages` 分批，或調高上限 |
| `422`，訊息是 `Invalid pages` | `pages` 格式錯誤，或頁碼超出範圍 |
| `422`，訊息是 `Layout recognition is off` | 服務設了 `OCR_LAYOUT=0` |
| `401` | 缺少金鑰或金鑰錯誤 |
| `413` | 檔案超過 `OCR_MAX_FILE_MB` |
| `429` | 同時的請求超過 `OCR_MAX_REQUESTS`。等 `Retry-After` 秒再送 |
| 閒置一段時間後，第一個請求比較慢 | 模型閒置 `OCR_IDLE_UNLOAD_SECONDS` 秒（預設 600）後會卸載，要重新載入，約多 2 秒。設 `0` 可關閉 |
| 突然慢數倍 | GPU 出錯，已自動改用 CPU。`curl -s http://localhost:8866/status` 的 `lastGpuError` 有原因；GPU 恢復後會自動切回 |
| `422`，訊息是 `Page N cannot be read` | 那一頁損壞，無法渲染 |
| 結果是空陣列 | `fileType` 填錯（PDF 填成 1），或頁面是空白 / 純圖 |
