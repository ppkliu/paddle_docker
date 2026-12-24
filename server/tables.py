"""Reads tables that have ruling lines from the lines themselves.

PP-StructureV3 predicts the structure of a table and the positions of its cells with two
models and pairs them up by order. When the counts differ, which cells with several lines of
text often cause, texts move to other rows, and a text that fits no cell is dropped. For a
table whose lines are drawn on the page neither can happen here: the lines give the cells,
and every text goes into the cell it lies in. Returns None when the lines do not form a
complete grid, and then the prediction is kept.
"""

import html

import cv2
import numpy as np
from paragraphs import join


CONTRAST = 12  # grey levels between a line and what is beside it

PROSE = 10  # a text line this many times as wide as high is part of a sentence


def _runs(flags, min_length: int = 1) -> list[tuple[int, int]]:
    """[start, end) of each run of true values."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_length]


def _positions(mask, axis: int, shortest: int, tolerance: int) -> list[int]:
    """Where the lines are: columns (axis 0) or rows (axis 1) with a long enough line."""
    lengths = np.count_nonzero(mask, axis=axis)
    centres = [(a + b - 1) // 2 for a, b in _runs(lengths >= shortest)]
    merged: list[list[int]] = []
    for centre in centres:
        if merged and centre - merged[-1][-1] <= tolerance:
            merged[-1].append(centre)
        else:
            merged.append([centre])
    return [sum(group) // len(group) for group in merged]


def _grid(gray, text_height: float, hat: int):
    """(xs, ys, vertical, horizontal line masks) of the lines darker or lighter than both sides."""
    height, width = gray.shape
    long_x, long_y = int(max(25, 1.6 * text_height)), int(max(15, 1.0 * text_height))
    # What is thicker than this is a filled area, a picture or the space between lines of text.
    thick = int(max(7, 0.3 * text_height))

    def thin(across):
        hat_image = cv2.morphologyEx(gray, hat, np.ones(across, np.uint8))
        return (hat_image > CONTRAST).astype(np.uint8)

    def long(mask, along):
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(along, np.uint8))

    # Where lines cross, neither differs from what is beside it, which cuts both into pieces.
    # So each direction is looked for with the lines of the other one filled in.
    level, upright = thin((thick, 1)), thin((1, thick))
    crossing = cv2.dilate(long(level, (1, long_x)), np.ones((3, 3), np.uint8))
    vertical = long(upright | crossing, (long_y, 1))
    crossing = cv2.dilate(vertical, np.ones((3, 3), np.uint8))
    horizontal = long(level | crossing, (1, long_x))
    near = int(max(4, 0.4 * text_height))
    # Lines may be slightly slanted or broken, so they are made thicker before measuring.
    horizontal = cv2.dilate(horizontal, np.ones((5, 9), np.uint8))
    vertical = cv2.dilate(vertical, np.ones((9, 5), np.uint8))
    ys = _positions(horizontal, 1, max(long_x, width // 12), near)
    xs = _positions(vertical, 0, long_y, near)
    return xs, ys, vertical, horizontal


def _close(positions: list[int], size: int, near: float) -> list[int]:
    """Add the edge of the table where it has no outer line."""
    if positions and positions[0] > near:
        positions = [0, *positions]
    if positions and positions[-1] < size - 1 - near:
        positions = [*positions, size - 1]
    return positions


def _cells(xs, ys, vertical, horizontal):
    """[(row, column, rows, columns)], or None if the areas between lines are not rectangles."""
    rows, columns = len(ys) - 1, len(xs) - 1
    owner = {(r, c): (r, c) for r in range(rows) for c in range(columns)}

    def root(cell):
        while owner[cell] != cell:
            cell = owner[cell]
        return cell

    def drawn(mask, y0, y1, x0, x1, along: int) -> bool:
        area = mask[max(0, y0) : y1, max(0, x0) : x1]
        return area.size > 0 and np.any(area, axis=1 - along).mean() > 0.8

    reach = 4
    for r in range(rows):
        for c in range(columns):
            y0, y1, x0, x1 = ys[r], ys[r + 1], xs[c], xs[c + 1]
            if c + 1 < columns and not drawn(vertical, y0, y1, x1 - reach, x1 + reach + 1, 0):
                owner[root((r, c + 1))] = root((r, c))
            if r + 1 < rows and not drawn(horizontal, y1 - reach, y1 + reach + 1, x0, x1, 1):
                owner[root((r + 1, c))] = root((r, c))
    groups: dict = {}
    for cell in owner:
        groups.setdefault(root(cell), []).append(cell)
    cells = []
    for members in groups.values():
        top, left = min(r for r, _ in members), min(c for _, c in members)
        tall = max(r for r, _ in members) - top + 1
        wide = max(c for _, c in members) - left + 1
        if tall * wide != len(members):
            return None
        cells.append((top, left, tall, wide))
    return sorted(cells)


def _solve(xs, ys, vertical, horizontal):
    """_cells, after leaving out up to a few lines that belong to a picture inside a cell.

    Changes xs and ys.
    """
    for _ in range(12):
        cells = _cells(xs, ys, vertical, horizontal)
        if cells or len(xs) <= 3 or len(ys) <= 3:
            return cells
        inner = [(np.any(vertical[:, max(0, x - 4) : x + 5], axis=1).mean(), xs, x) for x in xs[1:-1]]
        inner += [(np.any(horizontal[max(0, y - 4) : y + 5], axis=0).mean(), ys, y) for y in ys[1:-1]]
        share, positions, weakest = min(inner, key=lambda item: item[0])
        if share > 0.5:
            return None
        positions.remove(weakest)
    return None


def _fill(cells, xs, ys, texts, boxes):
    """The text of every cell, or None if too many texts do not fit into one."""
    contents: dict = {cell: [] for cell in cells}
    misfits = 0
    for text, (x0, y0, x1, y1) in zip(texts, boxes):
        best, share = None, 0.0
        for cell in cells:
            r, c, tall, wide = cell
            covered = min(x1, xs[c + wide]) - max(x0, xs[c]), min(y1, ys[r + tall]) - max(y0, ys[r])
            if min(covered) > 0:
                part = covered[0] * covered[1] / max((x1 - x0) * (y1 - y0), 1)
                if part > share:
                    best, share = cell, part
        misfits += share < 0.6
        if best:
            contents[best].append((y0, y1, x0, x1, text))
    if misfits > 0.05 * len(texts):
        return None
    if _hides_rows(contents):
        return None
    joined = {}
    for cell, lines in contents.items():
        rows: list[list] = []
        for line in sorted(lines):
            if rows and line[0] < (rows[-1][0][0] + rows[-1][0][1]) / 2:  # beside, not below
                rows[-1].append(line)
            else:
                rows.append([line])
        text = ""
        for row in rows:
            row.sort(key=lambda item: item[2])
            for line, following in zip(row, row[1:]):
                height = max(line[1] - line[0], following[1] - following[0])  # a bullet is low
                if following[2] - line[3] > 2 * height:
                    return None  # too far apart for one cell: a line between columns is missing
            for line in row:
                # A space at the end was in the PDF: the line was cut there.
                text = text + line[4].strip() if text.endswith(" ") else join(text, line[4].strip())
                text += " " * line[4].endswith(" ")
        joined[cell] = text.strip()
    return joined


def _hides_rows(contents) -> bool:
    """Whether the lines only separate groups of rows, or the header from the rest.

    Then most cells side by side hold the same number of short texts, at the same heights:
    one per row. In a cell where a text wraps, the cells beside it have fewer lines.
    """
    beside: dict = {}
    for (r, _, tall, _), lines in contents.items():
        if tall > 1 or not lines:
            continue
        shape = np.median([(x1 - x0) / max(y1 - y0, 1) for y0, y1, x0, x1, _ in lines])
        if len(lines) < 2 or shape < PROSE:
            beside.setdefault(r, []).append(sorted((y0 + y1) / 2 for y0, y1, *_ in lines))
    top = min(beside, default=0)
    for r, cells in beside.items():
        most = max(cells, key=len)
        if len(most) < 2 or (len(most) == 2 and (r == top or len(cells) < 3)) or len(cells) < 2:
            continue  # two lines in a header, or in one of two cells, are usually wrapped text
        step = float(np.median(np.diff(most)))
        alike = [
            c for c in cells
            if len(c) >= 0.6 * len(most) and len(c) > 1
            and np.mean([min(abs(y - other) for other in most) < 0.25 * step for y in c]) >= 0.8
        ]  # fmt: skip
        if len(alike) >= max(2, (0.6 if len(most) > 2 else 0.9) * len(cells)):
            return True
    return False


def _to_html(contents) -> str:
    rows: dict[int, list[str]] = {r: [] for r in range(max(r + t for r, _, t, _ in contents))}
    for (r, _, tall, wide), text in sorted(contents.items()):
        spans = (f' rowspan="{tall}"' if tall > 1 else "") + (f' colspan="{wide}"' if wide > 1 else "")
        rows[r].append(f"<td{spans}>{html.escape(text, quote=False)}</td>")
    return "<table>" + "".join(f"<tr>{''.join(cells)}</tr>" for cells in rows.values()) + "</table>"


def ruled_table(image, box, texts, boxes, tight: bool = False) -> str | None:
    """HTML of the table inside `box`; texts and boxes are the text lines of the whole page.

    tight: the boxes come from a PDF. They end at the ink of the characters, so they are lower
    than the boxes of OCR, and strokes of large letters would be taken for lines.
    """
    boxes = [[int(v) for v in b] for b in boxes]  # PaddleX's are int16, too small for an area
    inside = [
        (text, b) for text, b in zip(texts, boxes)
        if box[0] <= (b[0] + b[2]) / 2 <= box[2] and box[1] <= (b[1] + b[3]) / 2 <= box[3]
    ]  # fmt: skip
    if len(inside) < 4:
        return None
    text_height = float(np.median([b[3] - b[1] for _, b in inside])) * (1.5 if tight else 1)
    margin = 6
    x0, y0 = (max(0, int(v) - margin) for v in box[:2])
    crop = image[y0 : int(box[3]) + margin, x0 : int(box[2]) + margin]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    places = [(b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0) for _, b in inside]
    # Dark lines, then light lines on a coloured table.
    for hat in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
        xs, ys, vertical, horizontal = _grid(gray, text_height, hat)
        if len(xs) < 2 or len(ys) < 2:
            continue
        near = max(margin * 2, text_height)
        xs, ys = _close(xs, gray.shape[1], near), _close(ys, gray.shape[0], near)
        if len(xs) < 3 or len(ys) < 3:
            continue
        cells = _solve(xs, ys, vertical, horizontal)
        contents = cells and _fill(cells, xs, ys, [text for text, _ in inside], places)
        if contents:
            return _to_html(contents)
    return None
