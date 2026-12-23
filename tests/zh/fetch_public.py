#!/usr/bin/env python3
"""下載公開的真實中文文件，建立約 40 頁的測試集，格式符合 eval_ocr.py。

來源（固定版本，每次挑出的頁相同）：
  OmniDocBench v1.6        原始頁面與人工標註
  Real5-OmniDocBench       同一批頁面的掃描、彎折翻拍、翻拍螢幕版本

授權：OmniDocBench 只限研究用途，不得商用；Real5 沿用它的標註。
檔案只下載到 data/（不進版控），不要轉散布。

  python3 tests/zh/fetch_public.py                 # 放到 data/zh-public/，約 150 MB
  python3 tests/zh/eval_ocr.py data/zh-public      # 檔名的第一段是類別，結果會分類統計

只用標準函式庫。已下載的檔案會略過。
"""

from __future__ import annotations

import html
import json
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

HUB = "https://huggingface.co/datasets"
OMNI = f"{HUB}/opendatalab/OmniDocBench/resolve/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
REAL5 = f"{HUB}/PaddlePaddle/Real5-OmniDocBench/resolve/1db6dc4fb3ce6eea762f6b23cedfec10918d7566"

# 有這些內容的頁，標註沒有涵蓋頁面上所有的字，拿來算錯誤率不公平
INCOMPLETE = {"figure", "equation_isolated", "equation_caption", "text_mask", "table_mask",
              "need_mask", "abandon"}
MIN_CHARS = 150
CLEAN_PER_SOURCE = 3
# 類別 -> (Real5 的資料夾, 取乾淨頁面的前幾張)
VARIANTS = {
    "scan": ("Real5-OmniDocBench-Scanning", 8),
    "photo": ("Real5-OmniDocBench-Warping", 6),
    "screen": ("Real5-OmniDocBench-Screen-Photography", 4),
}


def page_text(page: dict) -> str:
    """依閱讀順序接起所有文字；表格只取儲存格內容，標題去掉 markdown 的 #。"""
    blocks = [b for b in page["layout_dets"] if b.get("text") or b.get("html")]
    blocks.sort(key=lambda b: (b.get("order") is None, b.get("order") or 0))
    lines = []
    for block in blocks:
        if block.get("html"):
            lines.append(html.unescape(re.sub(r"<[^>]+>", "\n", block["html"])))
        else:
            lines.append(re.sub(r"^#+\s*", "", block["text"], flags=re.M))
    return "\n".join(x for x in "\n".join(lines).splitlines() if x.strip())


def usable(page: dict, text: str) -> bool:
    return (not INCOMPLETE & {b["category_type"] for b in page["layout_dets"]}
            and "$" not in text and len(text) >= MIN_CHARS)


def download(url: str, target: Path) -> None:
    if target.exists():
        return
    part = target.with_suffix(".part")
    urllib.request.urlretrieve(url, part)  # noqa: S310 - 固定的 https 網址
    part.rename(target)


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/zh-public")
    out.mkdir(parents=True, exist_ok=True)
    annotations = out / "OmniDocBench.annotations"
    download(f"{OMNI}/OmniDocBench.json", annotations)

    traditional, clean, taken = [], [], Counter()
    pages = json.loads(annotations.read_text(encoding="utf-8"))
    for page in sorted(pages, key=lambda p: p["page_info"]["image_path"]):
        attr, text = page["page_info"]["page_attribute"], page_text(page)
        if not usable(page, text):
            continue
        image = page["page_info"]["image_path"]
        if attr["language"] == "traditional_chinese":
            traditional.append((image, text))
        elif (attr["language"] in ("simplified_chinese", "en_ch_mixed")
              and attr.get("subset") == "v1.5"  # Real5 只有原本的 1355 頁
              and attr["data_source"] != "newspaper"  # 整版報紙一頁兩萬字，會蓋過其他頁
              and taken[attr["data_source"]] < CLEAN_PER_SOURCE):
            taken[attr["data_source"]] += 1
            clean.append((taken[attr["data_source"]], attr["data_source"], image, text))
    # 每種來源輪流取，讓翻拍、掃描的子集也涵蓋各種來源
    clean.sort()

    jobs = [(f"trad_{i:02}", f"{OMNI}/images/", image, text)
            for i, (image, text) in enumerate(traditional, 1)]
    named = [(f"{source.replace('_', '-').lower()}-{n}", image, text)
             for n, source, image, text in clean]
    for name, image, text in named:
        kind = "handwriting" if name.startswith("note-") else "clean"
        jobs.append((f"{kind}_{name}", f"{OMNI}/images/", image, text))
    printed = [n for n in named if not n[0].startswith("note-")]
    for kind, (folder, count) in VARIANTS.items():
        jobs += [(f"{kind}_{name}", f"{REAL5}/{folder}/", image, text)
                 for name, image, text in printed[:count]]

    for name, base, image, text in jobs:
        download(base + urllib.parse.quote(image), out / (name + Path(image).suffix))
        (out / f"{name}.gt.txt").write_text(text, encoding="utf-8")
        print(name, len(text), "字")
    print(f"共 {len(jobs)} 頁：{dict(Counter(j[0].split('_')[0] for j in jobs))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
