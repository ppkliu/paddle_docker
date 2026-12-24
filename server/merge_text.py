"""Text layer and OCR of the same page, for pages where the text layer may be incomplete.

The text layer is exact, also below a stamp, but lacks the text inside pictures. The lines stay
where OCR found them, because the layout model expects such boxes; their text is corrected from
the text layer, and lines that OCR missed are added.
"""

import unicodedata
from difflib import SequenceMatcher
from typing import NamedTuple

import numpy as np

COVERED = 0.5  # share of an OCR line's width that the text layer also has
MISSED = 0.8  # OCR has less than this share of a line in the text layer, in width and characters
SAME_LINE = 0.6  # similarity of a line in both; less keeps what OCR read
MIN_AGREEMENT = 0.5  # of what both have; less means the text layer is mapped wrongly
MIN_CONTRAST = 16  # of 255; less means that nothing is visible there


class Piece(NamedTuple):
    text: str
    box: tuple[int, int, int, int]
    score: float


def _beside(a, b) -> bool:
    """Whether two boxes are on the same line: the middle of one is within the other."""
    return a[1] <= (b[1] + b[3]) / 2 <= a[3] or b[1] <= (a[1] + a[3]) / 2 <= b[3]


def _overlap(a, b) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0]))


def _pairs(text: str) -> list[str]:
    chars = [c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()]
    return [a + b for a, b in zip(chars, chars[1:])]


def _is_visible(image, box) -> bool:
    x0, y0, x1, y1 = box
    area = image[max(0, y0) : y1 + 1, max(0, x0) : x1 + 1]
    return bool(area.size) and int(area.max()) - int(area.min()) >= MIN_CONTRAST


def _length(text: str) -> int:
    return sum(not c.isspace() for c in text)


def _corrected(text: str, known: str) -> str | None:
    """The part of `known` that `text` is a reading of."""
    blocks = SequenceMatcher(None, text, known, autojunk=False).get_matching_blocks()[:-1]
    if not blocks:
        return None
    first, last = blocks[0], blocks[-1]
    # Wrong characters at the ends match nothing, but still have their place.
    start = max(0, first.b - first.a)
    end = last.b + len(text) - last.a
    # Punctuation that OCR missed.
    if not any(c.isalnum() for c in known[:start]):
        start = 0
    if not any(c.isalnum() for c in known[end:]):
        end = len(known)
    part = known[start:end].strip()
    if SequenceMatcher(None, text, part, autojunk=False).ratio() < SAME_LINE:
        return None
    if _length(part) < _length(text):  # e.g. a symbol that is drawn, not written
        return None
    return part


def merge(image, lines, read) -> list[Piece] | None:
    """OCR's pieces, corrected and completed by the lines (text, box) of the text layer.

    None = the text layer does not say what the page shows; use OCR alone.
    """
    found = [0] * len(lines)  # width that OCR has of each line
    merged, sources, same, total = [], [], 0, 0
    for piece in read:
        x0, y0, x1, y1 = piece.box
        touching = [
            i for i, line in enumerate(lines)
            if _beside(piece.box, line[1]) and _overlap(piece.box, line[1])
        ]  # fmt: skip
        # OCR leaves a margin around the text, the text layer does not.
        width = max(1, x1 - x0 - (y1 - y0) // 2)
        if sum(_overlap(piece.box, lines[i][1]) for i in touching) < COVERED * width:
            merged.append(piece)
            sources.append(())
            continue
        for i in touching:
            found[i] += _overlap(piece.box, lines[i][1])
        known = " ".join(lines[i][0] for i in sorted(touching, key=lambda i: lines[i][1][0]))
        pairs, known_pairs = _pairs(piece.text), set(_pairs(known))
        same += sum(pair in known_pairs for pair in pairs)
        total += len(pairs)
        text = _corrected(piece.text, known)
        merged.append(piece if text is None else Piece(text, piece.box, 1.0))
        sources.append(touching)
    if not total or same < MIN_AGREEMENT * total:
        return None
    # A line with wide gaps, such as cells side by side, can be complete without its width.
    read_length = [
        sum(_length(piece.text) for piece, source in zip(merged, sources) if i in source)
        for i in range(len(lines))
    ]
    missed = {
        i for i, line in enumerate(lines)
        if found[i] < MISSED * (line[1][2] - line[1][0])
        and read_length[i] < MISSED * _length(line[0])
        and _is_visible(image, line[1])
    }  # fmt: skip
    # The whole line replaces the parts of it that OCR has.
    merged = [p for p, source in zip(merged, sources) if not source or not missed.issuperset(source)]
    for i in sorted(missed):
        line = Piece(lines[i][0], tuple(lines[i][1]), 1.0)
        merged.insert(_place(line, merged), line)
    return merged


def _place(new: Piece, pieces) -> int:
    """After what is to the left of it on the same line, or else before the first line below."""
    left = [
        i for i, piece in enumerate(pieces)
        if _beside(piece.box, new.box) and piece.box[0] < new.box[0]
    ]  # fmt: skip
    if left:
        return max(left, key=lambda i: pieces[i].box[0]) + 1
    below = (i for i, piece in enumerate(pieces) if piece.box[1] >= new.box[3] - 1)
    return next(below, len(pieces))


def pieces_of(result) -> list[Piece]:
    """The lines of an OCR result."""
    return [
        Piece(text, tuple(int(v) for v in box), float(score))
        for text, box, score in zip(result["rec_texts"], result["rec_boxes"], result["rec_scores"])
    ]


def polygons(boxes) -> list[np.ndarray]:
    return [np.array([[a, b], [c, b], [c, d], [a, d]]) for a, b, c, d in boxes]
