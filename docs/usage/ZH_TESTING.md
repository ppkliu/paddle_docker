# 中文辨識測試

> 日期：2026-12-22

## 1. 檔案放哪裡

| 位置 | 放什麼 | 進版控 |
|------|--------|--------|
| `tests/zh/samples/` | 合成的測試 PDF 與標準答案（`make_samples.py` 產生，內容是原創文字，不含個資） | 是 |
| `data/zh-real/`（自行建立） | **真實業務文件**與人工整理的標準答案 | 否（`data/` 已在 `.gitignore`） |

真實文件可能含個資或機密，一律放 `data/` 底下，不要放進 `tests/`。
`data/` 也掛載在容器的 `/app/data`，容器內的工具可以直接讀。

每份測試檔要有一個同名的標準答案檔：

```
data/zh-real/
  合約A.pdf
  合約A.gt.txt      純文字；每頁之間用換頁字元（\f，Ctrl-L）分隔，順序與 PDF 頁序相同
  發票B.png
  發票B.gt.txt      圖片只有一頁，不需要 \f
```

也可以用 JSON：`<name>.gt.json`，格式 `{"pages": [["第 1 行", "第 2 行"], ...]}`。
標準答案的換行、空白不影響分數（比較前會去掉所有空白，並把全形英數轉成半形）。

## 2. 現有的中文測試資料

`tests/zh/samples/` 有 4 份、7 頁、共 1358 個字：

| 檔案 | 頁 | 內容 | 考驗的能力 |
|------|----|------|-----------|
| `zh_basic.pdf` | 2 | 簡體一頁、繁體一頁，黑體 | 基本簡繁辨識 |
| `zh_mixed.pdf` | 2 | 中英數混排（編號、金額、日期、網址、單位、各種括號）；小字條文 | 混排、標點、小字 |
| `zh_scan.pdf` | 1 | 繁體明體，加上傾斜、模糊、雜訊、低對比 | 模擬掃描品質 |
| `zh_rotated.pdf` | 2 | 上下顛倒的一頁、橫放的一頁 | 文件方向自動校正 |

要重新產生，或改內容後再產生（需要 Pillow 與 CJK 字型，例如 `fonts-noto-cjk`）：

```bash
python3 tests/zh/make_samples.py                 # 輸出到 tests/zh/samples/
python3 tests/zh/make_samples.py --font /path/to/font.ttc --out data/zh-gen
```

GPU 主機上沒有中文字型也沒關係：產生好的 PDF 已經在 repo 裡，直接評估即可。

## 3. 執行評估

服務啟動後（`./run.sh start`），在專案根目錄：

```bash
python3 tests/zh/eval_ocr.py                                   # 評估 tests/zh/samples/
python3 tests/zh/eval_ocr.py data/zh-real --max-cer 0.03       # 評估真實文件，門檻 3%
python3 tests/zh/eval_ocr.py --url http://<host>:8866 --show-diff
```

只用 Python 標準函式庫，不需要額外安裝。指標：

- **CER（字元錯誤率）**：編輯距離 ÷ 標準答案字數，越低越好。會受文字順序影響
- **召回率**：不看順序，標準答案的字有多少被辨識出來。CER 高、召回率也高時，通常是多欄版面的閱讀順序不同，不是辨識錯誤
- 任一頁 CER 超過 `--max-cer`（預設 5%）時結束碼為 1，可以放進部署後的檢查流程

`--show-diff` 會印出超標頁面的標準答案與辨識結果，方便比對。

## 4. 目前的結果

2026-12-22，現行設定（`config/OCR.yaml`，PP-OCRv6 medium 偵測與辨識）：

```
檔案                      頁    字數     CER     召回率      秒
zh_basic.pdf            1   193   0.00% 100.00%   11.6
zh_basic.pdf            2   206   0.00% 100.00%
zh_mixed.pdf            1   234   0.43%  99.57%    2.0
zh_mixed.pdf            2   120   0.00% 100.00%
zh_rotated.pdf          1   193   0.00% 100.00%    2.7
zh_rotated.pdf          2   206   0.00% 100.00%
zh_scan.pdf             1   206   0.00% 100.00%    1.0
整體 CER：0.07%（1358 字）
```

- 唯一的錯字是繁體頁上的「內」被辨識成簡體的「内」。PP-OCRv6 簡繁共用一個模型，
  **簡繁字形相近的字可能互換**，需要嚴格區分簡繁時，可以在後處理做簡繁轉換（例如 OpenCC）
- 第一份檔案的秒數含模型暖機
- 合成資料的字型乾淨、版面單純，分數會比真實文件好。**上線前請用 `data/zh-real/` 放幾份真實文件再測一次**，
  特別是：表格、直書、印章或手寫、多欄排版、傳真或手機翻拍的文件
