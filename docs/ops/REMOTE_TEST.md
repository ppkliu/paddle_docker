# 遠端主機：更新後的測試步驟

> 給在 GPU 主機上部署與驗收的人。先依 [REMOTE_DEPLOY.md](REMOTE_DEPLOY.md) 完成安裝（第 1 節）或更新（第 2 節）。
> 指令都在 `paddle_docker` 目錄執行；改過 `PADDLEOCR_PORT` 時，8866 要一起換。

## 1. 確認設定與版本

`.env` 要是這兩個值（都是預設值）。舊的 `.env` 可能還寫著 `OCR_LAYOUT=0`，那樣就沒有 markdown 與表格；執行 `./sync-env.sh --set OCR_LAYOUT=1`，再 `./run.sh restart`。

```
OCR_LAYOUT=1
OCR_JOBS=1
```

```bash
git log --oneline -1                                       # 與 GitHub 上最新的 commit 相同
until curl -fs http://localhost:8866/health; do sleep 5; done; echo
curl -s http://localhost:8866/status; echo
```

`/status` 要有 `"device":"gpu:0"`、`"fallbackActive":false`，以及 `layout` 與 `jobs` 兩個欄位。

有設 `OCR_API_KEY` 時：下面的 `curl` 都加 `-H "Authorization: Bearer <key>"`，Python 工具先 `export OCR_API_KEY=<key>`。

## 2. 基本驗收

```bash
./run.sh test                    # 測試 PDF 有辨識出文字
./run.sh test-layout             # 小表格圖有轉成表格；第一次會下載約 850 MB 模型。失敗時結束碼 1
python3 tests/zh/eval_ocr.py     # 中文錯字率（CER），整體約 0.07%
./check-server.sh --oom          # 品質、速度、記憶體，約 6–8 分鐘
```

`--oom` 會短暫佔滿 GPU；同一張卡上有其他程式時會自動略過。報告在 `data/server-check-*.md`，不含主機名稱與 IP。

## 3. 大檔（`/jobs`）

```bash
PDF=你的.pdf
curl -s -T "$PDF" -X POST "http://localhost:8866/jobs?fileType=0&layout=true"; echo     # 回應裡有 jobId
JOB=貼上jobId
curl -s "http://localhost:8866/jobs/$JOB"; echo                                          # 看 pagesDone
curl -s "http://localhost:8866/jobs/$JOB/result?from=1" > result.json                    # status 是 done 之後
```

一次最多回傳 50 頁；結果裡有 `next` 時，把 `from` 換成它再取一次。

**中斷接續**：處理到一半時執行 `docker restart paddleocr`，恢復後 `pagesDone` 應繼續增加，不會歸零。
重啟後要先載入模型，記憶體不足的主機可能要一分鐘以上，這段時間數字不動是正常的。

## 4. 文字來源與內容

```bash
python3 -c "
import json
for p in json.load(open('result.json'))['result']['ocrResults']:
    print(p['page'], p['textSource'], p.get('needsReview'))
    open(f\"page-{p['page']}.md\", 'w').write(p.get('markdown') or '')"
```

每頁的內容存成 `page-N.md`，與原文對照。

| `textSource` | 意思 |
|---|---|
| `textLayer` | 直接讀 PDF 的文字，沒有做 OCR |
| `mixed` | 以 PDF 的文字為準，OCR 補上圖裡的字 |
| `ocr` | 掃描頁，或 PDF 的文字不可信 |

| 建議準備的檔案 | 檢查什麼 |
|---|---|
| 有印章或大圖的電子檔 | 應為 `mixed`；被印章壓住的字有出來 |
| 純掃描檔 | 應為 `ocr`；讀得到內容 |
| 含表格的報表 | 逐一核對數字。沒有框線的多層表頭最容易出錯 |
| 100 頁以上的檔案 | 進度與總時間；同時送一個 1 頁的 `/ocr`，應在幾秒內回應 |

## 5. 速度

```bash
python3 tests/perf/bench.py "$PDF" -c 1 2 -n 5 --options '{"layout": true}' --json bench.json
```

保留 `bench.json`，下次更新後比較。差異在 ±15% 以內不算有變化。

## 6. 有問題時

- 查原因：`./run.sh logs`；`/status` 的 `lastGpuError`
- 退回舊版：[REMOTE_DEPLOY.md](REMOTE_DEPLOY.md) 第 4 節
- 回報時附上 `data/server-check-*.md`、有問題的頁碼與該頁的 `textSource`
