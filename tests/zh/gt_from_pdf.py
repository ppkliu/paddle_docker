"""用 PDF 本身的文字層產生標準答案，不必人工打字。

只適用電子檔 PDF（由 Word 等軟體匯出、文字可以選取）。掃描檔沒有文字層，會略過。
OCR 服務看到的是渲染後的影像，不會讀文字層，所以可以拿來當答案。
文字層的順序可能與 OCR 的閱讀順序不同，多欄或有表格時請看「召回率」而不是 CER。

在容器裡執行（需要 pypdfium2），檔案放在 data/ 底下：
  docker exec -i paddleocr python3 - /app/data/zh-real < tests/zh/gt_from_pdf.py
已存在的 .gt.txt / .gt.json 不會覆蓋。
"""

import sys
from pathlib import Path

import pypdfium2

MIN_CHARS_PER_PAGE = 20  # 比這少就當成掃描頁，整份略過，避免用殘缺的答案評分

for pdf in sorted(Path(sys.argv[1]).glob("*.pdf")):
    target = pdf.with_suffix(".gt.txt")
    if target.exists() or pdf.with_suffix(".gt.json").exists():
        print(f"略過 {pdf.name}：已有標準答案")
        continue
    document = pypdfium2.PdfDocument(pdf)
    pages = [page.get_textpage().get_text_range() for page in document]
    if min(len("".join(p.split())) for p in pages) < MIN_CHARS_PER_PAGE:
        print(f"略過 {pdf.name}：有頁面沒有文字層（可能是掃描檔）")
        continue
    target.write_text("\f".join(p.replace("\f", "\n") for p in pages), encoding="utf-8")
    print(f"已產生 {target.name}（{len(pages)} 頁）")
