"""文字層判斷、逐頁處理、重跑與快取的測試，不需要 GPU 或模型。

執行方式見 test_fallback.py。
"""

import base64
import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import documents  # noqa: E402
import layout  # noqa: E402
import ocr_api  # noqa: E402
import paragraphs  # noqa: E402
from merge_text import Piece, merge  # noqa: E402

SENTENCE = "The quarterly report was approved by the board"


def make_pdf(content: str, *, pages: int = 1, page_extra: str = "") -> bytes:
    """最小的 PDF：A4、Helvetica，另有一張可用 /Im1 畫出的 1x1 圖片。"""
    kids = " ".join(f"{5 + i} 0 R" for i in range(pages))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray"
        " /BitsPerComponent 8 /Length 1 >>\nstream\n0\nendstream",
    ]
    objects += [
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {5 + pages} 0 R {page_extra}"
        " /Resources << /Font << /F1 3 0 R >> /XObject << /Im1 4 0 R >> >> >>"
    ] * pages
    objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    out += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    return out.encode("latin-1")


def text_at(x: int, y: int, text: str, extra: str = "") -> str:
    return f"BT {extra} /F1 12 Tf {x} {y} Td ({text}) Tj ET\n"


class TextLayerTest(unittest.TestCase):
    def read(self, content, **kwargs):
        self.source = documents.PdfSource(make_pdf(content, **kwargs), 100)
        self.addCleanup(self.source.close)
        return self.source.text(0)

    def test_digital_page_is_read_with_positions(self):
        lines, reason = self.read(text_at(100, 742, SENTENCE) + text_at(100, 700, "Second line"))
        self.assertIsNone(reason)
        self.assertEqual([line.text for line in lines], [SENTENCE, "Second line"])
        left, top, right, bottom = lines[0][1]  # 倍率 2：x=100 -> 200，y=842-742 -> 200
        self.assertAlmostEqual(left, 200, delta=6)
        self.assertAlmostEqual(bottom, 200, delta=8)
        self.assertTrue(left < right and top < bottom)

    def test_text_drawn_twice_is_reported_once(self):
        lines, _ = self.read(text_at(100, 742, SENTENCE) * 2 + text_at(100, 700, SENTENCE))
        self.assertEqual(len(lines), 2)  # 位置不同的相同文字要保留

    def test_columns_on_one_line_are_split(self):
        lines, _ = self.read(text_at(50, 700, SENTENCE) + text_at(450, 700, "1,234"))
        self.assertEqual([line.text for line in lines], [SENTENCE, "1,234"])

    def test_close_cells_are_split_at_the_line_between_them(self):
        cells = text_at(100, 700, "Left cell name") + text_at(182, 700, "Right cell")
        lines, _ = self.read(text_at(100, 742, SENTENCE) + cells)
        self.assertEqual(len(lines), 2)  # 兩格在 PDF 裡是同一行
        self.assertEqual(len(layout.split_at_rules(self.source.image(0), lines)), 2)

        lines, _ = self.read(text_at(100, 742, SENTENCE) + cells + "179 690 m 179 720 l S\n")
        pieces = layout.split_at_rules(self.source.image(0), lines)
        self.assertEqual([text for text, _ in pieces], [SENTENCE, "Left cell name", "Right cell"])
        self.assertTrue(pieces[1][1][2] < 358 < pieces[2][1][0])  # x=179，倍率 2

    def test_neighbouring_tables_are_split_at_the_wide_gap(self):
        def pieces(x):  # 兩張並排的表格：前一張的數字後面是後一張的項目，中間沒有線
            row = text_at(100, 700, "2383.75") + text_at(x, 700, "Operating cost")
            lines, _ = self.read(text_at(100, 742, SENTENCE) + row)
            self.assertEqual(len(lines), 2)  # 在 PDF 裡是同一行
            return [text for text, _ in layout.split_at_rules(self.source.image(0), lines)[1:]]

        self.assertEqual(pieces(160), ["2383.75 ", "Operating cost"])  # 不在表格裡時會接回去，空格要留著
        self.assertEqual(pieces(148), ["2383.75 Operating cost"])  # 一般的字距

    def test_rotated_page_keeps_positions_inside_the_page(self):
        lines, _ = self.read(text_at(100, 742, SENTENCE), page_extra="/Rotate 90")
        width, height = self.source.size(0)
        self.assertGreater(width, height)
        left, top, right, bottom = lines[0][1]
        self.assertTrue(0 <= left < right <= width and 0 <= top < bottom <= height)
        self.assertGreater(bottom - top, right - left)  # 文字跟著頁面轉成直的

    def test_pages_that_need_ocr(self):
        sentence = text_at(100, 742, SENTENCE)
        cases = {
            "too little text": text_at(100, 742, "Title"),
            "hidden text": text_at(100, 742, SENTENCE, "3 Tr"),
            # 有大圖，但文字是舊的 OCR 結果：仍然不能用
            "hidden text ": "q 400 0 0 400 50 50 cm /Im1 Do Q " + text_at(100, 742, SENTENCE, "3 Tr"),
        }
        for expected, content in cases.items():
            self.assertEqual(self.read(content), (None, expected.strip()))
        # 文字可用，但頁面上可能還有別的字
        for expected, content in {
            "images": sentence + "q 400 0 0 400 50 50 cm /Im1 Do Q",
            "too many drawings": sentence + "0 0 m 9 9 l S\n" * 1001,
        }.items():
            lines, reason = self.read(content)
            self.assertEqual(([line.text for line in lines], reason), ([SENTENCE], expected))

    def test_small_logo_is_allowed(self):
        lines, _ = self.read(text_at(100, 742, SENTENCE) + "q 40 0 0 40 50 50 cm /Im1 Do Q")
        self.assertEqual(len(lines), 1)

    def test_garbled_text(self):
        good = [
            "本公司董事會決議通過一一三年度第三季財務報告，每股盈餘為新台幣二點五元。",
            "本公司董事会决议通过二〇二四年第三季度财务报告，每股收益为人民币二元。",
            SENTENCE,
        ]
        for text in good:
            self.assertIsNone(documents.garbled_reason(text), text)
        bad = {
            "unmapped characters": "\ue001\ue002\ue003" * 10,
            "implausible Han characters": "".join(chr(0x4E00 + 97 * i) for i in range(200)),
            "wrong encoding": good[1].replace("〇", "零").encode("gb2312").decode("latin-1"),
            "mostly symbols": "".join(chr(33 + i % 14) for i in range(60)),
        }
        for reason, text in bad.items():
            self.assertEqual(documents.garbled_reason(text), reason)
        self.assertEqual(documents.garbled_reason(SENTENCE, unmapped=5), "unmapped characters")


class PdfSourceTest(unittest.TestCase):
    def test_reported_size_is_the_rendered_size(self):
        source = documents.PdfSource(make_pdf("", page_extra="/Rotate 90"), 100)
        self.addCleanup(source.close)
        height, width = source.image(0).shape[:2]
        self.assertEqual(source.size(0), (width, height))
        self.assertAlmostEqual(source.image(0, 2.0).shape[1], width * 2, delta=2)

    def test_page_limit(self):
        with self.assertRaisesRegex(documents.PageError, "3 pages, 3 requested; at most 2"):
            documents.PdfSource(make_pdf("", pages=3), 2)
        self.assertEqual(len(documents.PdfSource(make_pdf("", pages=3), 0)), 3)
        part = documents.PdfSource(make_pdf("", pages=3), 2, "2-")  # 上限只算要處理的頁
        self.assertEqual([part.page_number(i) for i in range(len(part))], [2, 3])
        self.assertEqual((part.info.numPages, part.total_pages), (2, 3))

    def test_page_selection(self):
        cases = {None: [0, 1, 2, 3], "": [0, 1, 2, 3], "2": [1], "3-9": [2, 3], " 1 - 2 , 4": [0, 1, 3], "3,1,3-": [0, 2, 3]}
        for spec, expected in cases.items():
            self.assertEqual(documents.select_pages(spec, 4), expected, spec)
        for spec in ("0", "5", "3-2", "a", "1,,2", "-2", "1 2"):
            with self.assertRaises(documents.PageError, msg=spec):
                documents.select_pages(spec, 4)


class Item(dict):
    """像 PaddleX 的 OCRResult。"""

    @property
    def json(self):
        return {"res": {**self, "page_index": None}}


def item(text, score):
    return Item(rec_texts=[text], rec_scores=[score], rec_boxes=[[20, 40, 60, 80]], dt_polys=[])


class FakePipeline:
    def __init__(self, *items):
        self.items, self.calls = list(items), []

    def run(self, job, count):
        return [job(i) for i in range(count)]

    def predict(self, image, **options):
        self.calls.append((image.shape, options))
        return self.items.pop(0)

    try_predict = predict


class FakeSource:
    def __init__(self, pages, fail_at=None):
        self.pages, self.fail_at, self.prepared = pages, fail_at, 0

    def __len__(self):
        return self.pages

    def page_number(self, index):
        return index + 1

    def text(self, index):
        return (None, "test") if index % 2 else ([(f"text {index}", (1, 2, 3, 4))], None)

    def image(self, index, zoom=1.0):
        if index == self.fail_at:
            raise ValueError("broken page")
        self.prepared += zoom == 1.0
        return np.zeros((int(100 * zoom), int(80 * zoom), 3), np.uint8)


class ProcessTest(unittest.TestCase):
    def run_pages(self, pipeline, source, use_text=False, retry=0.02):
        return ocr_api.process(pipeline, source, ocr_api.Task({}, use_text, retry))

    def test_text_pages_skip_ocr_and_keep_the_order(self):
        pipeline = FakePipeline(item("ocr 1", 0.99), item("ocr 3", 0.99))
        pages = self.run_pages(pipeline, FakeSource(4), use_text=True)
        self.assertEqual(
            [p["prunedResult"]["rec_texts"][0] for p in pages], ["text 0", "ocr 1", "text 2", "ocr 3"]
        )
        self.assertEqual([p["textSource"] for p in pages], ["textLayer", "ocr"] * 2)

    def test_better_retry_is_kept_in_the_coordinates_of_the_page(self):
        pipeline = FakePipeline(item("abcd", 0.5), item("abcde", 0.95))
        page = self.run_pages(pipeline, FakeSource(1))[0]
        self.assertEqual(page["prunedResult"]["rec_texts"], ["abcde"])
        self.assertEqual(page["prunedResult"]["rec_boxes"], [[10, 20, 30, 40]])
        self.assertEqual((page["retried"], page["needsReview"]), (True, False))
        self.assertEqual(pipeline.calls[1][0], (200, 160, 3))
        self.assertEqual(pipeline.calls[1][1]["text_det_limit_side_len"], 2560)

    def test_worse_or_shorter_retry_is_dropped(self):
        for second in (item("abcd", 0.4), item("a", 0.99), item("", 0.0), None):  # None = VRAM 不足
            page = self.run_pages(FakePipeline(item("abcd", 0.5), second), FakeSource(1))[0]
            self.assertEqual(page["prunedResult"]["rec_texts"], ["abcd"])
            self.assertEqual(page["prunedResult"]["rec_boxes"], [[20, 40, 60, 80]])
            self.assertTrue(page["needsReview"])

    def test_no_retry_when_off_or_confident(self):
        page = self.run_pages(FakePipeline(item("abcd", 0.5)), FakeSource(1), retry=0)[0]
        self.assertEqual((page["retried"], page["needsReview"]), (False, True))
        page = self.run_pages(FakePipeline(item("abcd", 0.9)), FakeSource(1))[0]
        self.assertEqual((page["retried"], page["needsReview"]), (False, False))

    def test_unreadable_page_is_a_client_error(self):
        with self.assertRaises(ocr_api.HTTPException) as caught:
            self.run_pages(FakePipeline(item("x", 0.99)), FakeSource(2, fail_at=1))
        self.assertEqual(caught.exception.status_code, 422)


class MergeTest(unittest.TestCase):
    """文字層優先，OCR 補上文字層沒有的部分。"""

    def setUp(self):
        self.image = np.full((400, 400, 3), 255, np.uint8)
        self.image[::3] = 0  # 到處都看得到東西
        self.lines = [
            ("Reviewer", (10, 10, 90, 24)), ("Alice Chen", (100, 10, 190, 24)),
            ("Approved by the board", (10, 200, 190, 214)),
        ]  # fmt: skip

    def merge(self, *read):
        merged = merge(self.image, self.lines, [Piece(*piece) for piece in read])
        return merged and [(piece.text, piece.score) for piece in merged]

    def test_text_layer_wins_and_ocr_adds_the_rest(self):
        got = self.merge(
            ("Reviewer", (8, 8, 92, 26), 0.99),  # 旁邊的人名被印章壓住，OCR 沒讀到
            ("Approvcd by tne board", (8, 198, 192, 216), 0.9),
            ("label in a picture", (20, 100, 150, 120), 0.7),
        )
        self.assertEqual(got, [
            ("Reviewer", 1.0), ("Alice Chen", 1.0), ("Approved by the board", 1.0),
            ("label in a picture", 0.7),
        ])  # fmt: skip

    def test_lines_stay_where_ocr_found_them(self):
        self.lines = [("3", (14, 10, 19, 20)), ("Name   Alice", (100, 10, 200, 24))]
        read = [("3", (8, 5, 24, 25), 0.9), ("Narne", (98, 8, 140, 26), 0.8), ("Alice", (160, 8, 202, 26), 0.9)]
        merged = merge(self.image, self.lines, [Piece(*piece) for piece in read])
        self.assertEqual([piece.box for piece in merged], [box for _, box, _ in read])  # 不重複
        self.assertEqual([merged[0].text, merged[2].text], ["3", "Alice"])

    def test_line_of_which_ocr_has_only_a_part_is_replaced(self):
        self.lines = [("Reviewer Alice Chen", (10, 10, 190, 24))]
        self.assertEqual(
            self.merge(("Reviewer", (8, 8, 92, 26), 0.99)), [("Reviewer Alice Chen", 1.0)]
        )

    def test_text_layer_that_lacks_characters_does_not_replace_them(self):
        self.lines = [("Reviewer", (10, 10, 90, 24)), ("know 30", (100, 10, 190, 24)), ("m", (60, 100, 90, 114))]
        got = self.merge(
            ("Reviewer", (8, 8, 92, 26), 0.99), ("know 30°,", (98, 8, 192, 26), 0.9),
            ("6m", (55, 98, 70, 116), 0.9),
        )  # fmt: skip
        self.assertEqual([text for text, _ in got], ["Reviewer", "know 30°,", "6m"])

    def test_cells_that_are_one_line_in_the_pdf_stay_apart(self):
        self.lines = [("24m2 6m 4m", (20, 10, 340, 36))]  # 由右往左畫
        got = self.merge(
            ("6m", (13, 5, 74, 40), 0.9), ("4m", (135, 5, 197, 40), 0.9), ("24m²", (247, 5, 345, 40), 0.9)
        )
        self.assertEqual([text for text, _ in got], ["6m", "4m", "24m2"])

    def test_text_that_cannot_be_seen_is_left_out(self):
        self.image[5:30, 95:195] = 255  # 被蓋住
        got = self.merge(("Reviewer", (8, 8, 92, 26), 0.99))
        self.assertNotIn(("Alice Chen", 1.0), got)

    def test_wrongly_mapped_text_layer_is_not_used(self):
        self.assertIsNone(self.merge(("Ergebnis 2024", (8, 8, 192, 26), 0.99)))
        self.assertIsNone(self.merge(("far away", (300, 300, 390, 320), 0.99)))

    def test_page_fields(self):
        source = FakeSource(1)
        lines = [("abcdef", (20, 40, 60, 80)), ("lost", (20, 4, 60, 14))]
        source.text = lambda index: (lines, "images")
        source.image = lambda index, zoom=1.0: self.image
        task = ocr_api.Task({"use_doc_orientation_classify": None}, True, 0)
        pipeline = FakePipeline(item("abcdeX", 0.9))
        page = ocr_api.process(pipeline, source, task)[0]
        self.assertEqual(page["prunedResult"]["rec_texts"], ["lost", "abcdef"])
        self.assertEqual((page["textSource"], page["confidence"]), ("mixed", 1.0))
        self.assertFalse(pipeline.calls[0][1]["use_doc_orientation_classify"])
        page = ocr_api.process(FakePipeline(item("unlike", 0.9)), source, task)[0]
        self.assertEqual((page["prunedResult"]["rec_texts"], page["textSource"]), (["unlike"], "ocr"))


class FakeLayout:
    """像 PP-StructureV3：把頁面交給 general_ocr_pipeline，並改動它的結果。"""

    def __init__(self):
        self._pipeline = self
        self.general_ocr_pipeline = self.ocr
        self.ocr_calls, self.options = 0, None

    def ocr(self, images, **options):
        self.ocr_calls += 1
        yield {"rec_texts": ["from ocr"], "rec_boxes": [[50, 60, 79, 70]], "rec_scores": [0.9]}

    def predict(self, images, **options):
        self.options = options
        result = next(iter(self.general_ocr_pipeline(images)))
        yield result
        result["rec_texts"].append("changed")


class LayoutTextTest(unittest.TestCase):
    def test_text_layer_replaces_ocr_for_one_page_only(self):
        fake = FakeLayout()
        pipeline = layout.LayoutPipeline(fake)
        image, lines = np.zeros((100, 80, 3), np.uint8), [("text", (1, 2, 30, 14))]
        result = next(pipeline.predict([image], text_lines=lines, use_doc_unwarping=True))
        self.assertEqual((result["rec_texts"], result["rec_boxes"].tolist()), (["text"], [[1, 2, 30, 14]]))
        self.assertEqual((fake.ocr_calls, fake.options["use_doc_unwarping"]), (0, False))
        result = next(pipeline.predict([image], use_doc_unwarping=True))
        self.assertEqual(result["rec_texts"], ["from ocr"])
        self.assertEqual((fake.ocr_calls, fake.options["use_doc_unwarping"]), (1, True))
        self.assertEqual(lines, [("text", (1, 2, 30, 14))])

    def test_incomplete_text_layer_is_completed(self):
        fake = FakeLayout()
        pipeline = layout.LayoutPipeline(fake)
        image = np.zeros((100, 80, 3), np.uint8)
        image[::2] = 255
        lines = [("from ocr!", (50, 60, 79, 70)), ("text", (1, 2, 30, 14))]
        result = next(pipeline.predict([image], text_lines=lines, complete=False))
        self.assertEqual(result["rec_texts"], ["text", "from ocr!"])
        self.assertEqual((fake.ocr_calls, result[layout.TEXT_SOURCE]), (1, "mixed"))
        other = [("something else", (50, 60, 79, 70))]
        result = next(pipeline.predict([image], text_lines=other, complete=False))
        self.assertEqual(result["rec_texts"], ["from ocr"])
        self.assertNotIn(layout.TEXT_SOURCE, result)

    def test_pictures_are_returned_only_when_asked_for(self):
        class Item:
            def _to_markdown(self, pretty):
                picture = Image.fromarray(np.full((20, 30, 3), (200, 30, 30), np.uint8))
                return {
                    "markdown_texts": "before\n\n![](imgs/a.jpg)\n\nafter",
                    "markdown_images": {"imgs/a.jpg": picture, "imgs/table.jpg": picture},
                }

        self.assertEqual(layout.markdown_of(Item()), ("before\n\nafter", {}))
        text, images = layout.markdown_of(Item(), pictures=True)
        self.assertIn("![](imgs/a.jpg)", text)
        self.assertEqual(list(images), ["imgs/a.jpg"])  # 內文沒有引用的不回傳
        picture = Image.open(io.BytesIO(base64.b64decode(images["imgs/a.jpg"])))
        self.assertEqual((picture.format, picture.size), ("JPEG", (30, 20)))
        self.assertGreater(picture.getpixel((5, 5))[0], 150)  # 紅色沒有變成藍色

    def test_sideways_pages_go_through_ocr(self):
        wide, tall = ("a long line", (0, 0, 90, 10)), ("a long line", (0, 0, 10, 90))
        self.assertFalse(layout.is_sideways([wide, wide, tall, ("1", (0, 0, 5, 10))]))
        self.assertTrue(layout.is_sideways([tall, tall, wide]))
        self.assertFalse(layout.is_sideways([]))


class ParagraphTest(unittest.TestCase):
    def merge(self, *lines):
        return paragraphs.merge_lines([x[0] for x in lines], [x[1] for x in lines])

    def test_lines_of_a_paragraph_are_joined(self):
        merged = self.merge(
            ("第一段的第一行一直寫到", (40, 0, 400, 20)),
            ("最右邊，這裡結束。", (0, 25, 200, 45)),
            ("第二段另起一行，也寫到", (40, 50, 400, 70)),
            ("第二行。", (0, 75, 80, 95)),
        )
        self.assertEqual(merged, ["第一段的第一行一直寫到最右邊，這裡結束。", "第二段另起一行，也寫到第二行。"])

    def test_columns_headings_and_items_stay_apart(self):
        merged = self.merge(
            ("Heading", (0, 0, 400, 40)),
            ("left column goes", (0, 50, 200, 70)),
            ("right column goes", (250, 50, 450, 70)),
            ("on here", (0, 75, 200, 95)),
            ("there too", (250, 75, 450, 95)),
            ("1. an item", (0, 100, 200, 120)),
            ("2. an item", (0, 125, 200, 145)),
        )
        self.assertEqual(merged, ["Heading", "left column goes on here", "right column goes there too", "1. an item", "2. an item"])

    def test_columns_of_a_table_are_not_joined(self):
        lines = [(str(n), (0, 25 * n, 40, 25 * n + 20)) for n in range(4)]
        self.assertEqual(self.merge(*lines), ["0", "1", "2", "3"])

    def test_join(self):
        self.assertEqual(paragraphs.join("recog-", "nition"), "recognition")
        self.assertEqual(paragraphs.join("GPU-", "Based"), "GPU- Based")
        self.assertEqual(paragraphs.join("使用", "GPU"), "使用GPU")


class CacheTest(unittest.TestCase):
    def test_key_depends_on_file_and_options(self):
        key = ocr_api.ResultCache.key
        self.assertEqual(key(b"a", {"x": 1, "y": 2}), key(b"a", {"y": 2, "x": 1}))
        self.assertNotEqual(key(b"a", {"x": 1}), key(b"b", {"x": 1}))
        self.assertNotEqual(key(b"a", {"x": 1}), key(b"a", {"x": 2}))

    def test_oldest_unused_result_goes_first(self):
        noise = [np.random.default_rng(i).bytes(500).hex() for i in range(3)]
        cache = ocr_api.ResultCache(1400)
        cache.put("a", {"v": noise[0]})
        cache.put("b", {"v": noise[1]})
        self.assertEqual(cache.get("a"), {"v": noise[0]})
        cache.put("c", {"v": noise[2]})
        self.assertIsNone(cache.get("b"))
        self.assertIsNotNone(cache.get("a"))
        status = cache.status()
        self.assertLessEqual(status["bytes"], 1400)
        self.assertEqual((status["entries"], status["hits"], status["misses"]), (2, 2, 1))

    def test_too_large_result_is_not_stored(self):
        cache = ocr_api.ResultCache(10)
        cache.put("a", {"v": "x" * 100})
        self.assertEqual(cache.status()["entries"], 0)


if __name__ == "__main__":
    unittest.main()
