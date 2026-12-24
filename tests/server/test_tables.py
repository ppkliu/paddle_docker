"""框線表格的測試。執行方式見 test_fallback.py。"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from tables import ruled_table  # noqa: E402

XS, YS = (20, 200, 420, 700), (20, 80, 160, 220, 280)


class RuledTableTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((300, 720, 3), 255, np.uint8)
        self.texts, self.boxes = [], []

    def line(self, x0, y0, x1, y1, color=(0, 0, 0)):
        cv2.line(self.image, (x0, y0), (x1, y1), color, 2)

    def grid(self, **kwargs):
        for y in YS:
            self.line(XS[0], y, XS[-1], y, **kwargs)
        for x in XS:
            self.line(x, YS[0], x, YS[-1], **kwargs)

    def text(self, text, x, y, width=60, height=24):
        self.texts.append(text)
        self.boxes.append((x, y, x + width, y + height))

    def fill_cells(self):
        for r, y in enumerate(YS[:-1]):
            for c, x in enumerate(XS[:-1]):
                self.text(f"{r}{c}", x + 10, y + 8)

    def read(self, **kwargs):
        return ruled_table(self.image, (20, 20, 700, 280), self.texts, self.boxes, **kwargs)

    def test_wrapped_text_stays_in_its_cell(self):
        self.grid()
        self.fill_cells()
        self.text("第二行", 30, 120)
        table = self.read()
        self.assertIn("<tr><td>10第二行</td><td>11</td><td>12</td></tr>", table)
        self.assertEqual(table.count("<tr>"), 4)

    def test_a_line_cut_at_a_wide_gap_keeps_its_space(self):
        self.grid()
        self.fill_cells()
        self.texts[3] = "3.22 "
        self.text("获取", 110, 88)
        self.assertIn("<td>3.22 获取</td>", self.read())

    def test_low_boxes_from_a_pdf(self):
        self.grid()
        for r, y in enumerate(YS[:-1]):
            for c, x in enumerate(XS[:-1]):
                self.text(f"{r}{c}", x + 40, y + 12, height=16)
                self.line(x + 60, y + 8, x + 60, y + 28)  # 大字的筆畫：比字框高，比框線短
        self.assertIn("colspan", self.read())  # 筆畫被當成欄線
        self.assertEqual(self.read(tight=True).count("<td>"), 12)

    def test_a_bullet_belongs_to_its_text(self):
        self.grid()
        self.fill_cells()
        self.text("•", 30, 130, width=6, height=6)
        self.text("item", 60, 122)
        self.assertIn("<td>10•item</td>", self.read().replace(" ", ""))

    def test_light_lines_on_a_dark_table(self):
        self.image[:] = (150, 90, 40)
        self.grid(color=(255, 255, 255))
        self.fill_cells()
        self.assertEqual(self.read().count("<td>"), 12)

    def test_boxes_from_paddlex_are_int16(self):
        self.image = np.full((900, 2000, 3), 255, np.uint8)
        for y in (20, 100, 860):
            self.line(20, y, 1960, y)
        for x in (20, 990, 1960):
            self.line(x, 20, x, 860)
        for x in (30, 1000):
            for y in (40, 110, 190):
                self.text("a long line", x, y, width=940, height=40)  # 面積超過 32767
        boxes = np.array(self.boxes, np.int16)
        table = ruled_table(self.image, (20, 20, 1960, 860), self.texts, boxes)
        self.assertEqual(table.count("<td>"), 4)

    def test_merged_cells(self):
        self.grid()
        self.image[84:157, 190:210] = 255  # 第二列的前兩欄合併
        self.image[150:170, 424:697] = 255  # 第三欄的第二、三列合併
        for text, x, y in (("a", 30, 30), ("b", 210, 30), ("c", 430, 30), ("d", 30, 100),
                           ("e", 430, 120), ("f", 30, 170), ("g", 210, 170), ("<h>", 30, 230)):  # fmt: skip
            self.text(text, x, y)
        table = self.read()
        self.assertIn('<tr><td colspan="2">d</td><td rowspan="2">e</td></tr>', table)
        self.assertIn("&lt;h&gt;", table)

    def test_incomplete_lines_are_left_to_the_model(self):
        for y in (20, 80, 280):  # 只有表頭與外框：下面三列沒有橫線
            self.line(XS[0], y, XS[-1], y)
        for x in XS:
            self.line(x, 20, x, 280)
        for y in (30, 100, 160, 220):
            for x in XS[:-1]:
                self.text("x", x + 10, y)
        self.assertIsNone(self.read())

    def test_missing_vertical_line_is_left_to_the_model(self):
        self.grid()
        self.image[24:277, 415:425] = 255
        for y in YS[1:-1]:
            self.line(XS[0], y, XS[-1], y)
        self.fill_cells()
        self.assertIsNone(self.read())

    def test_no_lines(self):
        self.fill_cells()
        self.assertIsNone(self.read())


if __name__ == "__main__":
    unittest.main()
