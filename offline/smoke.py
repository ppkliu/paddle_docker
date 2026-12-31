"""離線映像的自我測試，在容器內執行：python3 /app/offline/smoke.py [--no-layout]

測中英文辨識與表格辨識。金鑰從環境變數 OCR_API_KEY 讀取，不會印出來。
"""
import base64
import io
import json
import os
import re
import sys
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont

URL = "http://127.0.0.1:8866"
TABLE = [["Pin", "Name"], ["1", "VDD"], ["2", "SCL"]]


def post(img, **options):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    body = {"file": base64.b64encode(buf.getvalue()).decode(), "fileType": 1, "visualize": False, "useCache": False}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OCR_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OCR_API_KEY"]
    req = urllib.request.Request(URL + "/ocr", json.dumps({**body, **options}).encode(), headers)
    start = time.time()
    with urllib.request.urlopen(req, timeout=900) as res:
        page = json.load(res)["result"]["ocrResults"][0]
    return page, time.time() - start


def check_text():
    font = ImageFont.truetype("/models/fonts/simfang.ttf", 64)
    img = Image.new("RGB", (1200, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.text((60, 80), "Hello PaddleOCR 2026", "black", ImageFont.load_default(size=64))  # 仿宋的 O 和 0 太像
    draw.text((60, 220), "中文文字辨识", "black", font)
    page, sec = post(img)
    text = "".join(page["prunedResult"]["rec_texts"]).replace(" ", "")
    ok = "HelloPaddleOCR2026" in text and "中文文字" in text
    print(f"{'✓' if ok else '✗'} 中英文辨識（{sec:.1f} 秒，含載入模型）：{text}")
    return ok


def check_table():
    font = ImageFont.load_default(size=26)
    img = Image.new("RGB", (420, 200), "white")
    draw = ImageDraw.Draw(img)
    for r, row in enumerate(TABLE):
        for c, cell in enumerate(row):
            x, y = 20 + c * 190, 15 + r * 56
            draw.rectangle([x, y, x + 190, y + 56], outline="black", width=2)
            draw.text((x + 20, y + 12), cell, "black", font)
    page, sec = post(img, layout=True)
    rows = [
        [re.sub("<[^>]+>", "", c).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
        for r in re.findall(r"<tr[^>]*>(.*?)</tr>", page.get("markdown") or "", re.S)
    ]
    ok = rows == TABLE
    print(f"{'✓' if ok else '✗'} 版面與表格辨識（{sec:.1f} 秒，含載入模型）：{rows}")
    return ok


def main():
    checks = [check_text]
    if "--no-layout" not in sys.argv and os.environ.get("OCR_LAYOUT", "1") == "1":
        checks.append(check_table)
    failed = False
    for check in checks:
        try:
            failed |= not check()
        except Exception as err:
            detail = err.read().decode(errors="replace")[:500] if hasattr(err, "read") else ""
            print(f"✗ {check.__name__}：{err} {detail}")
            failed = True
    with urllib.request.urlopen(URL + "/status", timeout=10) as res:
        status = json.load(res)
    print(f"裝置：{status['device']}，已降級到 CPU：{status['fallbackActive']}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
