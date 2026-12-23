#!/usr/bin/env python3
"""用標準答案評估 OCR 服務的中文辨識品質。

在目錄裡找所有 <name>.pdf（或 .png/.jpg）與同名的 <name>.gt.json 或 <name>.gt.txt，
送到 /ocr，逐頁計算：

  CER      字元錯誤率 = 編輯距離 / 標準答案字數（越低越好；比較前去掉所有空白）
  召回率   不看順序，標準答案的字元有多少被辨識出來（排除版面順序造成的誤判）
  精確率   不看順序，辨識結果的字元有多少是對的（多辨識出來的雜訊會讓它下降）

檔名以底線分段時，第一段當成類別，另外列出各類別的平均。

標準答案格式：
  .gt.json  {"pages": [["行", ...], ...]}
  .gt.txt   純文字，頁與頁之間用換頁字元 \\f 分隔（適合手動整理真實文件）

只用標準函式庫，可直接在主機上執行：
  python3 tests/zh/eval_ocr.py                        # 評估 tests/zh/samples/
  python3 tests/zh/eval_ocr.py data/zh-real --url http://localhost:8866 --max-cer 0.05
結束碼：任一頁 CER 超過 --max-cer 時為 1。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

HEADERS = {"Content-Type": "application/json"}
if os.environ.get("OCR_API_KEY"):  # 服務有設定金鑰時
    HEADERS["Authorization"] = f"Bearer {os.environ['OCR_API_KEY']}"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def normalize(text: str) -> str:
    # NFKC 把全形英數、全形空白統一成半形，再去掉所有空白
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if not ch.isspace())


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_gt(stem: Path) -> list[str] | None:
    js, txt = stem.with_suffix(".gt.json"), stem.with_suffix(".gt.txt")
    if js.exists():
        return ["\n".join(p) for p in json.loads(js.read_text(encoding="utf-8"))["pages"]]
    if txt.exists():
        return txt.read_text(encoding="utf-8").split("\f")
    return None


def call_ocr(url: str, path: Path, timeout: int, options: dict) -> tuple[list[str], float, list[dict]]:
    body = json.dumps({
        "file": base64.b64encode(path.read_bytes()).decode(),
        "fileType": 1 if path.suffix.lower() in IMAGE_EXT else 0,
        "visualize": False,
        # 要測的是 OCR 本身：不讀文字層（標準答案可能就來自文字層），也不拿快取
        "useTextLayer": False,
        "useCache": False,
        **options,
    }).encode()
    req = urllib.request.Request(f"{url}/ocr", body, HEADERS)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    elapsed = time.monotonic() - t0
    if data.get("errorCode") != 0:
        raise RuntimeError(f"{data.get('errorCode')} {data.get('errorMsg')}")
    results = data["result"]["ocrResults"]
    return ["\n".join(r["prunedResult"]["rec_texts"]) for r in results], elapsed, results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", default=str(Path(__file__).parent / "samples"))
    ap.add_argument("--url", default="http://localhost:8866")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--max-cer", type=float, default=0.05)
    ap.add_argument("--show-diff", action="store_true", help="印出 CER 超標頁面的辨識結果")
    ap.add_argument("--options", type=json.loads, default={}, metavar="JSON",
                    help='附加的請求參數，例如 \'{"retryLowConfidence": false}\'')
    ap.add_argument("--json", metavar="FILE", help="把每頁的結果存成 JSON，供前後比較")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.dir).iterdir()
                   if p.suffix.lower() in IMAGE_EXT | {".pdf"} and load_gt(p.with_suffix("")) is not None)
    if not files:
        print(f"{args.dir} 裡沒有成對的 檔案 + .gt.json/.gt.txt", file=sys.stderr)
        return 2

    failed = False
    total_err = total_len = 0
    groups: dict[str, list[tuple[float, float, float]]] = {}  # 檔名第一段 -> 每頁的 (CER, 召回率, 精確率)
    records = []
    print(f"{'檔案':<22}{'頁':>3}{'字數':>6}{'CER':>8}{'召回率':>8}{'秒':>7}")
    for path in files:
        gt_pages = load_gt(path.with_suffix(""))
        try:
            ocr_pages, elapsed, results = call_ocr(args.url, path, args.timeout, args.options)
        except Exception as exc:  # noqa: BLE001 - 單一檔案失敗不中斷整批
            print(f"{path.name:<22}  失敗：{exc}")
            failed = True
            continue
        for i, gt in enumerate(gt_pages):
            ref, hyp = normalize(gt), normalize(ocr_pages[i] if i < len(ocr_pages) else "")
            err = edit_distance(ref, hyp)
            cer = err / max(len(ref), 1)
            ref_c, hyp_c = Counter(ref), Counter(hyp)
            hits = sum(min(n, hyp_c[c]) for c, n in ref_c.items())
            recall, precision = hits / max(len(ref), 1), hits / max(len(hyp), 1)
            total_err, total_len = total_err + err, total_len + len(ref)
            groups.setdefault(path.name.split("_")[0], []).append((cer, recall, precision))
            records.append({"file": path.name, "page": i + 1, "chars": len(ref), "cer": cer, "recall": recall,
                            "precision": precision,
                            "seconds": elapsed if i == 0 else None, "text": hyp,
                            **{k: results[i].get(k) for k in ("textSource", "confidence", "retried", "needsReview")
                               if i < len(results)}})
            mark = "" if cer <= args.max_cer else "  ✗"
            failed |= bool(mark)
            secs = f"{elapsed:7.1f}" if i == 0 else " " * 7
            print(f"{path.name:<22}{i + 1:>3}{len(ref):>6}{cer:>8.2%}{recall:>8.2%}{secs}{mark}")
            if mark and args.show_diff:
                print("    標準：" + gt.replace("\n", " / "))
                print("    辨識：" + (ocr_pages[i] if i < len(ocr_pages) else "").replace("\n", " / "))
        if len(ocr_pages) != len(gt_pages):
            print(f"    頁數不符：辨識 {len(ocr_pages)} 頁，標準答案 {len(gt_pages)} 頁")
            failed = True
    if len(groups) > 1:
        # 每頁權重相同，字多的頁才不會蓋過其他頁
        print(f"\n{'類別（每頁平均）':<12}{'頁':>4}{'CER':>8}{'召回率':>8}{'精確率':>8}")
        for name, rows in [*sorted(groups.items()), ("全部", [r for g in groups.values() for r in g])]:
            cer, recall, precision = (sum(col) / len(rows) for col in zip(*rows))
            print(f"{name:<18}{len(rows):>4}{cer:>9.2%}{recall:>9.2%}{precision:>9.2%}")
    if args.json:
        Path(args.json).write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"整體 CER：{total_err / max(total_len, 1):.2%}（{total_len} 字）")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
