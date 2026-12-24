# 多文件併發處理：設計分析與建議

> **2026-12-23 更新**：服務已改成逐頁渲染，RAM 峰值不再隨頁數增加，本文「每頁 22 MiB」的數字是改動前的。現況見 [PERFORMANCE.md](PERFORMANCE.md) 1.6 節。
> 簡單的准入也已實作：檔案大小上限（413）、同時請求數上限（429）、`pages` 分批。
>
> **2026-12-24 更新**：`/jobs` 已實作（`server/jobs.py`），用法見 [API_USAGE.md](../usage/API_USAGE.md)。與本文設計的對照見第 9 節。

> 日期：2026-12-22。第 1 節是現況與實測，第 2 節之後是設計，**佇列部分尚未實作**。
> 已實作的只有：單一請求頁數上限 `OCR_MAX_PAGES`（取代 PaddleX 默默截斷到 10 頁的行為）。

目標：**能同時處理多份文件，但整台主機的記憶體峰值有上限，不會因為湧入大檔或很多檔而被撐爆。**

## 1. 現況與實測

### 1.1 單一容器沒有併發

PaddleX basic serving（`basic_serving/_app.py` 的 `PipelineWrapper`）把每個請求放進
一個 queue，由**單一 worker thread** 依序執行。原始碼註明這是為了繞過 Paddle Inference
的多執行緒 bug。因此：

- 同時送 N 個請求不會比較快，只會排隊；uvicorn 會一直保持連線，直到輪到它
- **隊頭阻塞**：一份 100 頁的 PDF（實測約 7.5 分鐘）會讓後面所有小檔一起等
- 排隊中的請求本體（base64 PDF）都留在 RAM 裡，沒有上限，大量湧入時會把 RAM 撐爆
- 沒有進度、沒有取消；client 斷線後，伺服器仍會把那份文件處理完

要讓吞吐量增加，必須是**多個程序**，不能是同一程序內的多個執行緒。

### 1.2 PDF 是整份先渲染進 RAM，再開始辨識

`serving/infra/utils.py` 的 `read_pdf` 會把**每一頁都渲染成影像並放進同一個 list**，
全部讀完才交給 pipeline。所以 RAM 峰值隨「單一請求的頁數」增加。

另外它有一個 `max_num_input_imgs` 參數，**預設 10**：超過 10 頁的 PDF 只處理前 10 頁，
回應仍是 `errorCode: 0`，多的頁被默默丟掉（實測 12 頁只回 10 頁）。
`server/serve.py` 已改成：一律讀完所有頁，超過 `OCR_MAX_PAGES`（預設 100）就回 `422`
並說明要切分。

### 1.3 頁數與記憶體、速度（實測）

4 GB 筆電 GPU，A4 每頁 30 行，渲染倍率 2.0，每種頁數都用剛重啟的容器量一次。
RAM 是容器的用量，含第一次請求的暖機配置；量測有約 ±0.2 GiB 的雜訊。

| 單一請求頁數 | RAM 峰值 | 處理完後 RAM | 處理時間 | 每頁秒數 |
|-------------|---------|-------------|---------|---------|
| 1 | 1.45 GiB | 1.41 GiB | 3.8 s | 3.8 |
| 2 | 1.78 GiB | 1.60 GiB | 8.2 s | 4.1 |
| 5 | 1.62 GiB | 1.41 GiB | 14.3 s | 2.9 |
| 10 | 1.87–2.09 GiB | 1.64–1.84 GiB | 23–25 s | 2.4 |
| 100 | **3.82 GiB** | **3.30 GiB** | 450 s | 4.5 |

結論：

- **RAM 峰值 ≈ 約 1.7 GiB 固定部分 + 每頁約 22 MiB**。1–10 頁的差距在雜訊範圍內，100 頁就多了約 2 GiB。
- **頁數多的請求處理完後也回不來**：100 頁後 RAM 停在 3.3 GiB。原因是 PaddleX 的 worker thread
  握著上一個請求的頁面影像，已在 `server/serve.py` 修正（30 頁後從 2.0 GiB 降到約 1.0 GiB），
  見 [MEMORY_TUNING.md](MEMORY_TUNING.md) 3.1 節。此表是修正前量的。
- **一次送 5–10 頁最有效率**（每頁 2.4–2.9 秒）；100 頁反而慢到每頁 4.5 秒（同時持有大量影像，記憶體壓力大）。
- VRAM 與頁數無關（偵測已限制尺寸），峰值約 1.5 GB，處理完回到約 0.5 GB。
  這是 FP32 的數字；預設改用 FP16 後峰值約 0.65 GB，以下容量估算偏保守。

所以「把大 PDF 切成每份 N 頁」能同時降低峰值、避免殘留、提高每頁速度。
**這就是佇列設計的核心：用「每個 worker 一次最多 N 頁」把每個程序的峰值固定住，再用 worker 數量控制併發。**

## 2. 設計總覽：記憶體預算式工作佇列

```
               ┌─────────────────────── OCR Gateway（輕量，不載入 Paddle）───────────────────────┐
client ─POST─▶ │ ① 准入：大小 / 磁碟水位 / 佇列容量  ──不通過──▶ 413 / 429 / 507                    │
 (串流上傳)     │ ② 串流寫入 spool 磁碟（不進 RAM、不轉 base64）                                     │
               │ ③ 數頁數，切成 chunk（每份 ≤ N 頁的小 PDF，用 pdfium 搬頁，不渲染）                 │
               │ ④ 寫入佇列：job 1 筆 + chunk M 筆                                                  │
               └───────────────────────────────┬───────────────────────────────────────────────────┘
                                               │ Postgres（SKIP LOCKED）或 Redis
                         ┌──────────────┬──────┴───────┬──────────────┐
                      worker-1       worker-2       worker-3       …   ← 數量 = 記憶體預算 / 每 worker 峰值
                         │ 一次領 1 個 chunk（≤ N 頁），處理完再領下一個
                         ▼
                   OCR 程序（現在這個容器，一個 worker 對應一個；OCR_MAX_PAGES = N）
                         │
                         ▼ 每個 chunk 的結果寫到磁碟 / DB
client ─GET /jobs/{id}─▶ 狀態、進度（完成頁數 / 總頁數）、已完成頁的結果；全部完成時依頁序合併
```

兩條原則：

1. **峰值由 worker 數 × 每 worker 峰值決定**，和排隊中的文件數量、文件大小都無關。
   排隊中的文件只佔磁碟，不佔 RAM。
2. **併發來自多個 worker 同時處理不同 chunk**。一份大檔的 chunk 會分散到多個 worker，
   所以大檔也變快；小檔因為公平排程，不會被大檔擋住。

## 3. 收件：大檔先落地，再決定接不接

### 3.1 一律串流到磁碟

現在的 API 要求整份檔案轉成 base64 放在 JSON 裡：100 MB 的 PDF 會變成約 133 MB 的字串，
加上解碼後的 bytes，在 RAM 裡同時存在 2–3 份。新的收件端點改成：

- `POST /jobs`，本體直接是 PDF（`Content-Type: application/pdf`）或 multipart，**邊收邊寫進 spool 目錄**，
  RAM 只用固定大小的緩衝（例如 1 MB）
- 寫完後才算雜湊（冪等用）、數頁數（pdfium 從檔案路徑開啟，不需要把整份讀進記憶體）
- 小檔也走同一條路，不另外分「小檔放 RAM、大檔放硬碟」兩套邏輯：磁碟寫入的成本相對 OCR 時間可以忽略

所以**超過 100 MB 的檔案可以收**，它只是佔 spool 磁碟比較多，以及被分到「大檔通道」（3.3）。

### 3.2 准入判斷（依序檢查，任一不通過就拒絕）

| 順序 | 檢查 | 時機 | 不通過時 |
|------|------|------|---------|
| 1 | `Content-Length` ≤ 單檔上限（例如 2 GB） | 收第一個 byte 之前 | `413`，不收本體 |
| 2 | spool 磁碟剩餘空間 − 這個檔案大小 ≥ 保留水位（例如 20% 或 20 GB） | 收之前 | `507 Insufficient Storage`，或 `429` |
| 3 | 該通道的待處理頁數 + 預估頁數 ≤ 通道上限 | 收之前用大小估頁數，收完後用實際頁數再檢查一次 | `429` + `Retry-After` |
| 4 | 單一 client 的待處理頁數 ≤ 個人上限（多租戶時） | 收完後 | `429` |
| 5 | 實際頁數 ≤ 單檔頁數上限（例如 2000 頁） | 收完後 | `413` |

- 收完後才發現超限時，刪掉 spool 暫存檔再回錯誤（這是暫存資料，不是使用者檔案）。
- **佇列容量用「待處理頁數」計算，不是「待處理文件數」或「位元組」**：處理時間與頁數成正比，
  一份 500 頁和 500 份 1 頁的工作量一樣。
- `Retry-After` = 該通道待處理頁數 ÷ 近 10 分鐘的每秒處理頁數，給 client 一個合理的等待時間。
- 單一 PDF 的頁數無法在收完前得知，第 3 項先用「檔案大小 ÷ 平均每頁大小」估，這只是為了能提早拒絕，
  收完後一定再用實際頁數判斷。

### 3.3 兩條通道：互動與大檔

| 通道 | 條件 | 待處理頁數上限（例） | 排程權重 |
|------|------|-------------------|---------|
| interactive | ≤ 20 頁且 ≤ 20 MB | 500 頁 | 3 |
| bulk | 其他（包含 > 100 MB 的檔案） | 20000 頁（受 spool 磁碟限制） | 1 |

- worker 每領 4 個 chunk，大約 3 個來自 interactive、1 個來自 bulk；某條通道是空的就全部給另一條，算力不浪費。
- 大檔通道上限設得高，是因為它只佔磁碟；真正的保護是第 2 項的磁碟水位。
- 同一通道內**按文件輪流**取 chunk（round-robin by job），一份 2000 頁的檔不會佔滿所有 worker。

## 4. 切分與峰值控制

### 4.1 chunk 大小 N

依 1.3 的實測，**N = 8 頁**是建議預設：

- 每頁速度在 5–10 頁這段最好
- 峰值仍在約 2 GiB，接近 1 頁時的水準
- 每個 chunk 約 20 秒，失敗重試的代價小，進度回報也夠細

切分用 pdfium 把頁面搬到新的 PDF（`PdfDocument.new()` + `import_pages`），不渲染，
100 MB 的 PDF 切完只需數秒，RAM 用量很小。切好的小 PDF 也放在 spool。

### 4.2 每台主機開幾個 worker

```
每 worker 峰值 RAM   ≈ 1.7 GiB + N × 22 MiB      （N = 8 時約 1.9 GiB；保守取 2.2 GiB）
每 worker 峰值 VRAM  ≈ 1.5 GB（與 N 無關）

worker 數 = min( floor((主機可用 RAM − Gateway 與系統保留) / 2.2 GiB),
                 Σ 各卡 floor((卡的可用 VRAM − 安全餘量) / 1.5 GB),
                 實測吞吐不再上升時的數量 )
```

| 主機 | RAM 限制 | VRAM 限制 | 建議起點 |
|------|---------|----------|---------|
| 16 GB RAM、1 張 4 GB 卡 | 5 | 2 | 1–2 |
| 64 GB RAM、1 張 24 GB 卡 | 25 | 14 | 3–4，再實測 |
| 256 GB RAM、4 張 80 GB 卡 | 100 | 200 | 每卡 3–4，再實測 |

VRAM 夠時，瓶頸會變成 GPU 算力與 CPU 前後處理（PDF 渲染、影像縮放）。每加一個 worker 都量一次吞吐，
不再上升就停。

**整台主機的 RAM 峰值 = worker 數 × 2.2 GiB + Gateway**，和湧入多少文件無關，這是這個設計要保證的性質。

### 4.3 每個 OCR 程序自己的保護

- `OCR_MAX_PAGES` 設成 N：就算有人繞過 Gateway 直接打 OCR 容器，也送不進大請求
- `OCR_RELEASE_MEMORY=1`：每個 chunk 結束後歸還 VRAM 與 RAM
- 每處理一定數量的 chunk（例如 500 個）或常駐 RAM 超過門檻（例如 3 GiB）時，worker 停止領工作、
  重啟自己的 OCR 程序。這是長時間運作的保險；因為是在兩個 chunk 之間重啟，不會中斷工作
- 容器設 `mem_limit`（例如 3 GiB）：超出時被 OOM kill 的只有這一個 worker，chunk 會因租約到期而重試（5.2）

## 5. 佇列與狀態

### 5.1 資料表（Postgres 版）

```sql
CREATE TABLE ocr_job (
  id           uuid PRIMARY KEY,
  client_id    text NOT NULL,
  lane         text NOT NULL,            -- interactive | bulk
  sha256       text NOT NULL,            -- 檔案雜湊，與參數雜湊一起做冪等
  params_hash  text NOT NULL,
  spool_path   text NOT NULL,
  size_bytes   bigint NOT NULL,
  pages        int NOT NULL,
  pages_done   int NOT NULL DEFAULT 0,
  status       text NOT NULL,            -- queued | running | done | partial | failed | cancelled
  params       jsonb NOT NULL,           -- OCR 參數（useTextlineOrientation 等）
  created_at   timestamptz NOT NULL DEFAULT now(),
  finished_at  timestamptz,
  expires_at   timestamptz               -- 結果與 spool 檔的保存期限
);
CREATE UNIQUE INDEX ON ocr_job (sha256, params_hash) WHERE status <> 'cancelled';

CREATE TABLE ocr_chunk (
  job_id       uuid REFERENCES ocr_job(id),
  seq          int,                      -- 第幾個 chunk
  page_from    int NOT NULL,             -- 1-based，含
  page_to      int NOT NULL,
  status       text NOT NULL,            -- queued | leased | done | failed | cancelled
  attempts     int NOT NULL DEFAULT 0,
  lease_until  timestamptz,
  worker       text,
  result_path  text,
  error        text,
  PRIMARY KEY (job_id, seq)
);
```

worker 領工作（同一通道內，正在跑的 chunk 越少的文件越優先，其次是越早送來的）：

```sql
UPDATE ocr_chunk c SET status = 'leased', worker = $1, attempts = attempts + 1,
       lease_until = now() + interval '5 minutes'
WHERE (c.job_id, c.seq) = (
  SELECT c2.job_id, c2.seq FROM ocr_chunk c2 JOIN ocr_job j ON j.id = c2.job_id
  WHERE j.lane = $2 AND (c2.status = 'queued' OR (c2.status = 'leased' AND c2.lease_until < now()))
  ORDER BY (SELECT count(*) FROM ocr_chunk x WHERE x.job_id = c2.job_id AND x.status = 'leased'),
           j.created_at, c2.seq
  FOR UPDATE OF c2 SKIP LOCKED LIMIT 1)
RETURNING *;
```

沒有 Postgres、只要單機的話，可以用 Redis（每條通道一個 list，加上 job 輪流的 list），或 SQLite（單一 Gateway 程序內排程）。
重點是佇列裡只放「chunk 的路徑與頁碼」，**不放檔案內容**。

### 5.2 失敗、重試、OOM

| 狀況 | 處理 |
|------|------|
| worker 掛掉或被 OOM kill | 租約到期（例如 5 分鐘，worker 每 30 秒延長一次）後，chunk 自動回到可領取狀態 |
| OCR 回 5xx 或逾時 | 重試，最多 3 次，間隔遞增 |
| 同一 chunk 連續 OOM | 對半切成兩個 chunk 再排入；切到 1 頁仍失敗，用較小的 `textDetLimitSideLen`（例如 960）再試一次 |
| 仍然失敗 | 只把這幾頁標記為失敗，其他頁照常完成；job 狀態是 `partial`，結果中列出失敗的頁碼與原因 |
| 檔案損壞、加密 PDF | 收件時數頁數就會失敗，直接回 `422`，不進佇列 |

### 5.3 取消與清理

- `DELETE /jobs/{id}`：未開始的 chunk 標記取消；正在跑的 chunk 跑完後丟棄結果
- spool 檔與結果檔在 `expires_at` 後由背景清理（例如完成後保留 24 小時），清理時檢查磁碟水位
- 磁碟高於高水位時，先清最舊的已完成結果，再拒收新件（3.2 的第 2 項）

## 6. API 草案

```
POST /jobs                         本體 = PDF 或圖片（串流）；參數放 query string
  ?lane=auto&callback=<url>&useTextlineOrientation=true
  → 202 {"jobId": "...", "pages": 312, "lane": "bulk", "position": 1840, "etaSeconds": 760}
  → 413（太大 / 頁數太多）、422（無法解析）、429 + Retry-After（佇列滿）、507（磁碟不足）

GET /jobs/{id}                     → {"status": "running", "pages": 312, "pagesDone": 96,
                                      "failedPages": [], "etaSeconds": 410}
GET /jobs/{id}/result?from=1&to=50 → 已完成頁的結果（與現在 /ocr 的 ocrResults 相同格式，依頁序）
DELETE /jobs/{id}                  → 取消

POST /ocr                          保留現在的同步介面，給 ≤ N 頁的小檔；內部也走佇列的 interactive 通道
```

- 結果按頁取得，client 不需要等全部完成，也避免一次回傳數百頁的大 JSON
- 送同一份檔案、同樣參數時，回傳既有的 jobId（冪等）
- `callback` 可選：完成時 POST 通知，client 就不必輪詢

## 7. 實作路線

| 階段 | 內容 | 改動範圍 | 解決的問題 |
|------|------|---------|-----------|
| 0（已完成） | `OCR_MAX_PAGES`：取消默默截斷，超過上限回 422 | `server/serve.py` | 超過 10 頁的頁被丟掉 |
| 1 | 多副本 + 負載平衡（`least_conn`，每副本同時只轉 1 個請求）；client 自行切頁 | compose、反向代理 | 吞吐量；但仍同步、仍有隊頭阻塞 |
| 2 | Gateway + 佇列 + worker（本文第 3–6 節），worker 呼叫現有 OCR 容器 | 新增 gateway 服務；OCR 容器不改 | 峰值可控、大檔落地、公平排程、429、進度、重試 |
| 3 | worker 在程序內直接 `create_pipeline`（省掉 HTTP 與 base64） | worker | 每個 chunk 省掉 base64 編解碼與 1.33 倍的傳輸量 |

階段 1 可以跳過，直接做階段 2；階段 2 的 worker 本身就是「多副本」。

另一個選項是 PaddleX 以 Triton 為基礎的高性能服務化方案（動態批次、多實例），適合「大量小圖、追求單卡吞吐」。
但部署與維運複雜很多，而且 PDF 的切頁、排程、進度仍要自己做，現階段不建議。

## 8. 驗收方式

- **峰值上限**：同時送 20 份 100 頁 PDF 加上 1 份 300 MB PDF，整台主機的 RAM 不超過「worker 數 × 2.2 GiB + Gateway」，
  而且 Gateway 的 RAM 不隨上傳檔案大小增加
- **公平性**：處理大檔期間持續送 1 頁 PDF，小檔的 P95 延遲不超過「一個 chunk 的時間 × 2」
- **背壓**：待處理頁數超過上限時回 429，`Retry-After` 與實際可以送件的時間誤差在 2 倍內；磁碟低於水位時回 507
- **回收**：持續送件 30 分鐘，每個 worker 的 RAM 在 chunk 之間不逐步上升（或在門檻處被重啟）
- **故障**：`docker kill` 一個 worker，它手上的 chunk 在租約到期後由其他 worker 完成，該文件結果完整
- **正確性**：切分後合併的結果與整份送出的結果逐頁相同（頁序、頁數一致）

## 9. 已實作的部分（2026-12-24）

做在 OCR 服務裡，沒有另外的 gateway、資料庫或 worker：單機一張 GPU 時，多一層服務不會更快。

| 設計 | 狀態 |
|------|------|
| 上傳直接寫磁碟、413 / 422 / 429 / 507 | 已實作 |
| 進度、分段取結果、取消、過期清理 | 已實作 |
| 公平：大檔不擋小檔 | 已實作，每次 4 頁，工作之間輪流 |
| 重啟後接續、壞頁只跳過該頁 | 已實作，狀態存成檔案。同一批頁讓程序中止 3 次就放棄該頁 |
| 多台主機或多張 GPU 共用一個佇列 | 未實作，需要時再用第 5 節的資料表 |
| 完成時通知（callback）、相同檔案回傳同一編號、預估時間 | 未實作 |

實測（筆電 GPU，4 GB VRAM）：

| 項目 | `/jobs` | `/ocr`（base64） |
|------|--------|-----------------|
| 上傳時多用的 RAM | 193 MB 檔案：+19 MB | 80 MB 檔案：+560 MB |
| 193 MB、480 頁的檔案 | 3.0 秒收完 | 拒收（上限 100 MB） |
| 10 頁含版面，模型已載入 | 9.4 秒 | 8.3 秒 |
| 1 頁的 `/ocr`，同時有大檔工作 | 2.6 秒（平時 0.7 秒） | — |

3 份檔案的結果與 `/ocr` 逐頁相同。處理到第 4 頁時強制中止服務，重啟後從第 5 頁繼續，最後結果也相同。
第 8 節的驗收項目中，還沒做 20 份同時送與連續 30 分鐘的測試。
