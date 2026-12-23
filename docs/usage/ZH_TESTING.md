# 中文辨識測試

> 日期：2026-12-22

## 1. 檔案放哪裡

| 位置 | 放什麼 | 進版控 |
|------|--------|--------|
| `tests/zh/samples/` | 合成的測試 PDF 與標準答案（`make_samples.py` 產生，內容是原創文字，不含個資） | 是 |
| `data/zh-public/`（`fetch_public.py` 下載） | 公開的真實中文文件 46 頁與人工標註，見第 5 節 | 否 |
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

## 5. 公開測試集

### 5.1 有沒有標準的測試集

**PaddleOCR 沒有公開自己的評測集**：官方文件說 PP-OCRv5 的評測集是自建資料，找不到下載位置，也沒有查到 PP-OCRv6 的資料。
公開資料中查過的（2026-12-23）：

| 資料集 | 內容 | 授權 | 適合嗎 |
|--------|------|------|--------|
| [OmniDocBench](https://huggingface.co/datasets/opendatalab/OmniDocBench) v1.6 | 1651 頁真實 PDF 頁面，人工標註到文字行；約 880 頁簡體與中英混合、13 頁繁體 | **只限研究，不得商用** | **採用**。PaddleOCR 官方也用它評估 PP-StructureV3 |
| [Real5-OmniDocBench](https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench) | 上面 1355 頁的掃描、彎折、翻拍螢幕、光線、歪斜版本，由 PaddlePaddle 發布 | Apache-2.0，但標註沿用 OmniDocBench | **採用** |
| [CC-OCR](https://huggingface.co/datasets/wulipc/CC-OCR) | 7058 張，含中文文件照片 | MIT（資料本身未另外說明） | 備選，問答格式，要轉換 |
| [tw-ocr](https://huggingface.co/datasets/voidful/tw-ocr) | 繁體 7.6 萬筆 | 每筆不同，部分限研究；要登入同意條款 | 需要大量繁體時再評估 |
| [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench) | 1403 份 PDF | ODC-BY | 否，只有英文 |
| [PaddleOCR 文件列出的資料集](https://www.paddleocr.ai/latest/en/datasets/datasets.html) | 街景、合成的單行文字、印章 | 未註明 | 否，沒有整頁的真實文件 |

### 5.2 使用

```bash
python3 tests/zh/fetch_public.py                                          # 46 頁，約 85 MB
python3 tests/zh/eval_ocr.py data/zh-public --max-cer 9 --json before.json  # 只看數字，不設門檻
```

- 每次挑出的頁相同（固定版本、固定順序）。排除含圖、公式或遮蔽區的頁，因為它們的標註沒有涵蓋所有文字
- **看召回率與精確率，不要看 CER**。這些頁有多欄和表格，閱讀順序不同就會讓 CER 飆高
- 授權只限研究用途。內部量測是否算商用，請自行確認；不要轉散布檔案

### 5.3 結果（2026-12-23，每頁平均）

| 類別 | 頁 | 召回率：改動前 → 後 | 精確率：改動前 → 後 |
|------|----|-------------------|-------------------|
| clean 原始頁面 | 18 | 95.95% → 96.92% | 98.76% → 98.96% |
| scan 掃描 | 8 | 97.76% → 97.76% | 99.31% → 99.31% |
| photo 彎折翻拍 | 6 | 91.21% → 91.14% | 98.29% → 99.03% |
| screen 翻拍螢幕 | 4 | 95.36% → 95.36% | 98.91% → 98.91% |
| handwriting 手寫筆記 | 3 | 93.27% → 93.27% | 95.15% → 95.15% |
| trad 繁體 | 7 | 93.20% → 93.47% | 98.31% → 98.54% |
| **全部** | 46 | **95.00% → 95.41%** | **98.50% → 98.71%** |

「改動後」指加上低分重跑。46 頁中有 5 頁觸發，4 頁變好、1 頁維持原結果，以 F1 看沒有頁變差：

| 頁 | F1：前 → 後 | 秒：前 → 後 | 仍標記 `needsReview` |
|----|-----------|-----------|--------------------|
| clean_research-report-3 | 0.850 → 0.958 | 3.1 → 6.4 | |
| photo_magazine-1 | 0.936 → 0.956 | 1.5 → 3.6 | |
| trad_01 | 0.893 → 0.910 | 1.2 → 3.7 | 是 |
| clean_magazine-1 | 0.967 → 0.971 | 1.4 → 4.0 | |
| scan_magazine-1 | 0.961（不採用重跑） | 1.3 → 3.8 | 是 |

**門檻 2% 是用同一批 46 頁訂出來的，數字會偏樂觀**，要用自己的文件再確認。繁體只有 7 頁，而且多是港陸文件，不能代表台灣的業務文件。
