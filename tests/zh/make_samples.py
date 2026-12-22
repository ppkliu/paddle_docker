#!/usr/bin/env python3
"""產生中文 OCR 測試 PDF 與對應的標準答案（ground truth）。

每份樣本輸出兩個檔案到 --out 目錄：
  <name>.pdf      點陣 PDF（模擬掃描件，沒有文字層）
  <name>.gt.json  {"pages": [["第 1 行", "第 2 行", ...], ...]}

文字全部是為測試寫的原創內容，不含真實個資。需要 Pillow 與一套 CJK 字型
（預設找 Noto Sans/Serif CJK，找不到時用 --font 指定 .ttf/.otf/.ttc）。

用法：
  python3 tests/zh/make_samples.py                 # 輸出到 tests/zh/samples/
  python3 tests/zh/make_samples.py --out data/zh   # 輸出到其他目錄
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DPI = 150
PAGE_W, PAGE_H = int(8.27 * DPI), int(11.69 * DPI)  # A4
MARGIN = int(0.8 * DPI)

SIMPLIFIED = [
    "文字识别服务测试文件（简体）",
    "本文件用于检查中文识别的准确率。",
    "系统收到文件后，先把每一页转换成图片，",
    "再检测文字所在的位置，最后逐行识别内容。",
    "识别结果包含文字、置信度与文字框坐标。",
    "如果页面方向不正确，会先自动旋转再处理。",
    "处理大型文件时，建议分批上传，避免占用过多内存。",
    "常见的错误包括：字体过小、扫描模糊、页面倾斜。",
    "请在上线之前，用真实的业务文件再测试一次。",
    "测试日期：二〇二六年十二月二十二日",
]

TRADITIONAL = [
    "文字辨識服務測試文件（繁體）",
    "本文件用於檢查繁體中文辨識的準確率。",
    "會議紀錄：討論新版系統的部署時程與驗收標準。",
    "與會人員一致同意，先在測試環境驗證三週。",
    "驗收項目包括：處理速度、記憶體用量、辨識品質。",
    "若發現錯誤，請填寫問題單並附上原始檔案。",
    "所有資料應妥善保管，不得任意對外傳送。",
    "下次會議將檢討測試結果，並決定是否正式上線。",
    "負責單位：資訊服務組　聯絡分機：一二三四",
    "附註：繁體與簡體字形差異較大的字，例如「體、號、與、當」。",
]

MIXED = [
    "混合內容測試 Mixed Content Test",
    "訂單編號：A2026-1222-0042",
    "金額：NT$ 12,345.67 元（含稅 5%）",
    "日期：2026/12/22 14:30，期限 30 天",
    "電話：(02) 1234-5678 轉 99",
    "網址：https://example.com/docs/ocr",
    "型號 PP-OCRv6 的 GPU 記憶體峰值約 1.5 GB",
    "第 3 季營收成長 18.5%，毛利率 42%",
    "注意：「引號」、『雙引號』、（括號）與【方括號】",
    "數字與單位：25°C、3.5 kg、120 km/h、1/4",
]

SMALL_FONT = [
    "小字測試：本段使用較小的字型，模擬合約或說明書的附註文字。",
    "第一條　本服務僅供內部測試使用，不得用於其他用途。",
    "第二條　使用者應自行確認辨識結果，系統不保證完全正確。",
    "第三條　上傳的文件在處理完成後，應依規定期限刪除。",
    "第四條　如有疑問，請洽系統管理單位。",
]


def find_font(family: str, explicit: str | None) -> tuple[str, int]:
    """回傳 (字型檔路徑, ttc 內的索引)。"""
    if explicit:
        return explicit, 0
    try:
        path = subprocess.run(
            ["fc-match", "-f", "%{file}", family],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        path = ""
    if not path:
        raise SystemExit(f"找不到字型 {family}，請用 --font 指定 CJK 字型檔")
    if path.lower().endswith(".ttc"):
        for index in range(16):
            try:
                name = ImageFont.truetype(path, 20, index=index).getname()[0]
            except OSError:
                break
            if name == family:
                return path, index
    return path, 0


def render_page(lines: list[str], font: ImageFont.FreeTypeFont, line_gap: float = 1.9) -> Image.Image:
    page = Image.new("L", (PAGE_W, PAGE_H), 255)
    draw = ImageDraw.Draw(page)
    size = font.size
    y = MARGIN
    for line in lines:
        draw.text((MARGIN, y), line, font=font, fill=0)
        y += int(size * line_gap)
    return page


def degrade(page: Image.Image, seed: int) -> Image.Image:
    """模擬掃描：輕微傾斜、模糊、雜訊、對比降低。"""
    rng = random.Random(seed)
    page = page.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, fillcolor=255)
    page = page.filter(ImageFilter.GaussianBlur(0.8))
    noise = Image.effect_noise(page.size, 18).point(lambda v: v - 128)
    page = Image.eval(page, lambda v: 40 + v * 190 // 255)  # 灰底、淡字
    return Image.blend(page, noise.convert("L"), 0.08).point(lambda v: max(0, min(255, v)))


def save(out: Path, name: str, pages: list[Image.Image], gt: list[list[str]]) -> None:
    pdf = out / f"{name}.pdf"
    rgb = [p.convert("RGB") for p in pages]
    rgb[0].save(pdf, save_all=True, append_images=rgb[1:], resolution=DPI, quality=85)
    (out / f"{name}.gt.json").write_text(
        json.dumps({"pages": gt}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{pdf}  {len(pages)} 頁  {pdf.stat().st_size // 1024} KB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).parent / "samples"))
    ap.add_argument("--font", help="CJK 字型檔，覆蓋自動搜尋（所有樣本共用）")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def font(family: str, size: int) -> ImageFont.FreeTypeFont:
        path, index = find_font(family, args.font)
        return ImageFont.truetype(path, size, index=index)

    sans_sc = font("Noto Sans CJK SC", 30)
    sans_tc = font("Noto Sans CJK TC", 30)
    serif_tc = font("Noto Serif CJK TC", 30)
    small_tc = font("Noto Sans CJK TC", 19)

    # 1. 簡體 + 繁體，兩頁
    save(out, "zh_basic", [render_page(SIMPLIFIED, sans_sc), render_page(TRADITIONAL, sans_tc)],
         [SIMPLIFIED, TRADITIONAL])
    # 2. 中英數混合 + 小字（明體）
    save(out, "zh_mixed", [render_page(MIXED, serif_tc), render_page(SMALL_FONT, small_tc, 2.2)],
         [MIXED, SMALL_FONT])
    # 3. 模擬掃描品質
    save(out, "zh_scan", [degrade(render_page(TRADITIONAL, serif_tc), 1)], [TRADITIONAL])
    # 4. 方向：上下顛倒、橫放（考驗文件方向分類）
    save(out, "zh_rotated",
         [render_page(SIMPLIFIED, sans_sc).rotate(180),
          render_page(TRADITIONAL, sans_tc).rotate(90, expand=True)],
         [SIMPLIFIED, TRADITIONAL])


if __name__ == "__main__":
    main()
