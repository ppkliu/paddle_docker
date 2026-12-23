"""Joins the text lines of a page into paragraphs, from their positions alone.

A rule of thumb, not layout analysis: it does not restore the reading order of columns, and
the cells of a table stay separate lines. For those, use the layout option.
"""

import re

_NEW_ITEM = re.compile(
    r"\s*([•●▪■◆○□➢✓\-–—*]\s|[（(]?[0-9０-９一二三四五六七八九十]{1,3}[)）、.．](?![0-9])"
    r"|\[[0-9]{1,3}\]|[①-⑳]|第.{1,4}[章節节條条])"
)


# A line narrower than this many times its height is not continued by the next one. Such lines
# are mostly table cells, where joining would mix the rows of a column: "51 52 53".
MIN_WIDTH = 8


def _wide(char: str) -> bool:
    """Characters written without spaces between words."""
    return "\u2e80" <= char <= "\u9fff" or "\uf900" <= char <= "\ufaff" or "\uff00" <= char <= "\uffef"


def join(first: str, second: str) -> str:
    if not first or not second:
        return first + second
    if first[-1] == "-" and first[-2:-1].isalpha() and second[0].islower():
        return first[:-1] + second
    if _wide(first[-1]) or _wide(second[0]):
        return first + second
    return f"{first} {second}"


def _continues(last, line, gap_before) -> bool:
    """Whether `line` is the next line of the paragraph that ends with `last`."""
    left, top, right, bottom = last
    new_left, new_top, new_right, new_bottom = line
    height, new_height = bottom - top, new_bottom - new_top
    size = max(height, new_height, 1)
    if abs(height - new_height) > 0.35 * size:
        return False  # a heading and its text
    if right - left < MIN_WIDTH * height:
        return False
    gap = new_top - bottom
    if not -0.5 * size < gap < 1.2 * size:
        return False
    if gap_before is not None and gap > gap_before + 0.5 * size:
        return False  # more space than between the lines so far
    if min(right, new_right) - max(left, new_left) < 0.5 * min(right - left, new_right - new_left):
        return False  # another column
    if right < new_right - 2 * size:
        return False  # the last line stopped short: its paragraph is over
    return new_left < left + 1.2 * size  # otherwise the new line is indented


def merge_lines(texts, boxes) -> list[str]:
    """Paragraphs in the order of their first lines."""
    paragraphs = []  # [text, last box, gap between its lines]
    for text, box in zip(texts, boxes):
        if not text.strip():
            continue
        box = [int(v) for v in box]
        best = None
        if not _NEW_ITEM.match(text):
            candidates = [p for p in paragraphs if _continues(p[1], box, p[2])]
            best = min(candidates, key=lambda p: abs(box[1] - p[1][3]), default=None)
        if best is None:
            paragraphs.append([text.strip(), box, None])
        else:
            best[0] = join(best[0], text.strip())
            best[2] = box[1] - best[1][3]
            best[1] = box
    return [p[0] for p in paragraphs]
