# 轉檔品質與效能測試

> 日期：2026-12-23。「轉檔」指 PDF 或圖片轉成文字。測試工具都只用 Python 標準函式庫，在專案根目錄執行。

## 1. 什麼時候跑哪些

| 時機 | 要跑的 |
|------|--------|
| 部署後 | `./run.sh test`、第 2 節的內建測試集、第 3 節併發 1 |
| 改設定、換模型、升級 PaddleX | 全部，並與改之前的結果比較 |
| 上線前 | 全部，**必須包含真實文件** |

## 2. 轉檔品質

### 2.1 內建測試集

```bash
python3 tests/zh/eval_ocr.py          # 4 份 7 頁，目前整體 CER 0.07%
```

### 2.2 公開的真實文件

```bash
python3 tests/zh/fetch_public.py
python3 tests/zh/eval_ocr.py data/zh-public --max-cer 9     # 看召回率與精確率
```

來源、授權與目前分數見 [ZH_TESTING.md](ZH_TESTING.md) 第 5 節。`eval_ocr.py` 預設關閉文字層與快取，測的是 OCR 本身。

### 2.3 自己的業務文件

放在 `data/zh-real/`（不進版控）。取得標準答案有兩種方式：

```bash
# 電子檔 PDF（文字可以選取）：用 PDF 的文字層自動產生答案，不必打字
docker exec -i paddleocr python3 - /app/data/zh-real < tests/zh/gt_from_pdf.py
# 掃描檔：人工整理成同名的 .gt.txt，格式見 ZH_TESTING.md 第 1 節

python3 tests/zh/eval_ocr.py data/zh-real --max-cer 0.03 --show-diff
```

要模擬掃描品質又不想打字：把電子檔 PDF 印出來再掃描，沿用電子檔的答案。

建議每類至少 10 頁，並分類看結果，不要只看總平均：

| 類別 | 主要看 | 建議門檻（起始值，依業務調整） |
|------|--------|------------------------------|
| 乾淨的電子檔 | CER | ≤ 1% |
| 一般掃描 | CER | ≤ 3% |
| 多欄、表格 | 召回率（順序不同會讓 CER 失真） | ≥ 97% |
| 手機翻拍、傳真、印章、手寫 | 召回率 | 先量測，再決定要不要支援 |

### 2.4 CER 看不出來的項目，人工抽查

- **關鍵欄位**：金額、日期、編號一個字錯就是錯。每類抽 20 個欄位，記錄完全正確的比例
- **頁數**：`eval_ocr.py` 會檢查頁數是否相符
- **表格**：一般 OCR 只輸出文字行。`layout: true` 會保留欄列關係，有完整框線時最可靠；沒有框線的多層表頭可能錯位，要逐欄核對
- **直書、簡繁互換**：用 `--show-diff` 看

## 3. 效能

```bash
python3 tests/perf/bench.py data/load10.pdf -c 1 2 4 -n 12 --json before.json
```

回報延遲 P50 / P95、每秒頁數、RAM 與 VRAM 峰值。任何請求失敗、同一份檔案的文字不一致，或測試中改用了 CPU，都算失敗。
`data/` 不進版控，請自備一份約 10 頁、有代表性的 PDF。

筆電 GPU（4 GB）的結果，供對照：

| 檔案 | 併發 | P50 | P95 | 頁/秒 | RAM 峰值 | VRAM 峰值 |
|------|------|-----|-----|-------|---------|----------|
| 密集 10 頁 | 1 | 8.2 s | 9.9 s | 1.15 | 1915 MiB | 697 MiB |
| 密集 10 頁 | 2 | 17.3 s | 20.5 s | 1.06 | 2401 MiB | 697 MiB |
| 中文 2 頁 | 1 | 1.0 s | 1.1 s | 1.96 | 1432 MiB | 697 MiB |

- **併發加倍時，頁/秒不會增加，延遲會加倍**。服務一次只處理一個請求，這是正常結果
- 每組只有 4–10 個請求，P95 只能參考。正式量測建議 `-n 30` 以上
- 上表是改成逐頁處理之前的數字，之後的比較見 [PERFORMANCE.md](../analysis/PERFORMANCE.md) 1.6 節
- `bench.py` 不使用快取。要單獨測 OCR 速度時加 `--options '{"useTextLayer": false}'`
- 同一設定重跑約有 ±15% 的差異，低於這個幅度不要當成改善

### 其他情境

| 測試 | 做法 | 通過標準 |
|------|------|---------|
| 大檔 | `bench.py` 送接近 100 頁的 PDF，`-n 2` | 成功，RAM 峰值接近 10 頁時的數字 |
| 長時間 | `-c 2 -n 200` | 前後的 RAM、VRAM 峰值沒有持續上升 |
| CPU 模式 | `OCR_DEVICE=cpu ./run.sh restart` 後跑一次 | 知道降級時會慢多少，並據此設定 client 的逾時 |
| GPU 降級 | `docker run --rm -e OCR_DEVICE=cpu -v "$PWD:/repo:ro" paddleocr:latest python3 -B -m unittest discover -s /repo/tests/server` | 全部通過 |

## 4. 判斷一次改動可不可以採用

用同一台主機、同一批檔案比較改動前後：

1. 品質：各類 CER 上升不超過 0.1 個百分點，關鍵欄位正確率不下降
2. 速度：超過 ±15% 才算有差
3. 記憶體：峰值不超過原本的 1.1 倍，或有明確理由
