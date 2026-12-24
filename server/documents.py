"""The pages of one uploaded file, produced one at a time.

A PDF is not rendered up front: each page is either read from its text layer or rendered
when it is asked for, so RAM does not grow with the number of pages.
"""

import ctypes
import re
import unicodedata
from pathlib import Path
from typing import NamedTuple

import cv2
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from paddlex.inference.serving.infra import utils as serving_utils
from paddlex.inference.serving.infra.models import PDFInfo, PDFPageInfo
from paddlex.inference.utils.pdf_rendering import (
    estimate_pdf_render_pixels,
    render_pdf_page_to_numpy,
)
from paddlex.inference.utils.pdfium_lock import pdfium_lock
from paddlex.utils.flags import PDF_MIN_RENDER_SCALE, PDF_RENDER_SCALE

# A text layer is used alone only when the page passes every one of these checks. If it is good
# but may lack something the page shows, OCR completes it; if it cannot be trusted, the page
# goes through OCR alone. Being too strict costs time while being too loose costs text.
MIN_CHARS = 20
MAX_IMAGE_SHARE = 0.05  # of the page area: larger images may contain text
MAX_PATHS = 1000  # text converted to outlines
MAX_BAD_CHARS = 0.01  # unmapped, private use or control characters
MAX_RARE_HAN = 0.05  # Han characters in no common charset: a wrong character mapping
MAX_LATIN_EXTENDED = 0.3  # e.g. GBK bytes read as Latin-1
MIN_ALNUM = 0.5  # shifted encodings turn letters into punctuation
MIN_GAP = 3  # pixels between two characters that may have a table line between them
# Drawn on the page but missing from the text layer.
_VISIBLE_ANNOTATIONS = {
    pdfium_c.FPDF_ANNOT_WIDGET,
    pdfium_c.FPDF_ANNOT_FREETEXT,
    pdfium_c.FPDF_ANNOT_STAMP,
    pdfium_c.FPDF_ANNOT_INK,
}
_HAN_CHARSETS = ("big5hkscs", "gb2312", "shift_jis", "euc_kr")


class Line(NamedTuple):
    """A line of a text layer; positions are pixels of the rendered page."""

    text: str
    box: tuple[int, int, int, int]  # left, top, right, bottom
    gaps: tuple = ()  # (index of the character after the gap, left, right)


class PageError(serving_utils.ImageTooLargeError):
    """Pages that were asked for but cannot be served; the message is for the client."""


def select_pages(spec: str | None, total: int) -> list[int]:
    """Page indices for a selection like "1-5,8,10-" (from 1); None = all pages."""
    if spec is None or not spec.strip():
        return list(range(total))
    chosen = set()
    for part in spec.split(","):
        match = re.fullmatch(r"\s*(\d+)\s*(-?)\s*(\d*)\s*", part)
        if not match or (match[3] and not match[2]):
            raise PageError(f"Invalid pages: {part.strip()!r}; use a form like 1-5,8,10-")
        first = int(match[1])
        last = int(match[3]) if match[3] else total if match[2] else first
        if not 1 <= first <= total or last < first:
            raise PageError(f"Invalid pages: {part.strip()!r}; the file has {total} pages")
        chosen.update(range(first - 1, min(last, total)))
    return sorted(chosen)


def _in_common_charset(char: str) -> bool:
    for charset in _HAN_CHARSETS:
        try:
            char.encode(charset)
            return True
        except UnicodeEncodeError:
            pass
    return False


def garbled_reason(text: str, unmapped: int = 0) -> str | None:
    """Why this text cannot be trusted, or None. It cannot see a wrong but plausible mapping."""
    chars = [c for c in text if not c.isspace()]
    if len(chars) < MIN_CHARS:
        return "too little text"
    total = len(chars)
    bad = sum(c == "\ufffd" or unicodedata.category(c) in ("Cc", "Cn", "Co", "Cs") for c in chars)
    if (bad + unmapped) / total > MAX_BAD_CHARS:
        return "unmapped characters"
    han = [c for c in chars if "\u3400" <= c <= "\u9fff"]
    if han and sum(not _in_common_charset(c) for c in han) / len(han) > MAX_RARE_HAN:
        return "implausible Han characters"
    if sum("\u0080" <= c <= "\u024f" for c in chars) / total > MAX_LATIN_EXTENDED:
        return "wrong encoding"
    if sum(c.isalnum() for c in chars) / total < MIN_ALNUM:
        return "mostly symbols"
    return None


def _normalize(char: str) -> str:
    """Some PDFs store radicals, compatibility ideographs or ligatures instead of plain text."""
    if "\u2f00" <= char <= "\u2fdf" or "\uf900" <= char <= "\ufaff" or "\ufb00" <= char <= "\ufb06":
        return unicodedata.normalize("NFKC", char)
    return char


def _layout_reasons(page) -> tuple[str | None, str | None]:
    """(why the text layer cannot be used, why it may lack something the page shows)."""
    raw, incomplete = page.raw, None
    for i in range(pdfium_c.FPDFPage_GetAnnotCount(raw)):
        annotation = pdfium_c.FPDFPage_GetAnnot(raw, i)
        subtype = pdfium_c.FPDFAnnot_GetSubtype(annotation)
        pdfium_c.FPDFPage_CloseAnnot(annotation)
        if subtype in _VISIBLE_ANNOTATIONS:
            incomplete = "form fields or annotations"
    width, height = page.get_size()
    image_area, paths = 0.0, 0
    for obj in page.get_objects(max_depth=15):
        if obj.type == pdfium_c.FPDF_PAGEOBJ_TEXT:
            mode = pdfium_c.FPDFTextObj_GetTextRenderMode(obj.raw)
            if mode in (pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE, pdfium_c.FPDF_TEXTRENDERMODE_CLIP):
                return "hidden text", None  # the old OCR result inside a scanned PDF
        elif obj.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
            if obj.level > 0:
                incomplete = "image inside a form"  # its size on the page is not known here
                continue
            left, bottom, right, top = obj.get_bounds()
            image_area += max(0, right - left) * max(0, top - bottom)
        elif obj.type == pdfium_c.FPDF_PAGEOBJ_PATH:
            paths += 1
    if image_area > MAX_IMAGE_SHARE * width * height:
        incomplete = "images"
    if paths > MAX_PATHS:
        incomplete = "too many drawings"
    return None, incomplete


def _read_chars(page, textpage, width: int, height: int):
    """Yield (character, box in pixels or None, unmapped); None ends a line."""
    raw = textpage.raw
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    x, y = ctypes.c_int(), ctypes.c_int()

    def to_pixels(px, py):
        pdfium_c.FPDF_PageToDevice(page.raw, 0, 0, width, height, 0, px, py, x, y)
        return x.value, y.value

    high = 0
    for i in range(pdfium_c.FPDFText_CountChars(raw)):
        code = pdfium_c.FPDFText_GetUnicode(raw, i)
        if 0xD800 <= code < 0xDC00:
            high = code
            continue
        if 0xDC00 <= code < 0xE000 and high:
            code = 0x10000 + ((high - 0xD800) << 10) + (code - 0xDC00)
        high = 0
        if code in (0x0A, 0x0D):
            yield None
            continue
        char = "-" if code in (0x02, 0xFFFE) else chr(code)  # pdfium marks line-end hyphens so
        box = None
        if pdfium_c.FPDFText_GetCharBox(raw, i, left, right, bottom, top):
            (x0, y0), (x1, y1) = (to_pixels(left.value, top.value), to_pixels(right.value, bottom.value))
            # Sorting also covers rotated pages.
            box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        unmapped = pdfium_c.FPDFText_HasUnicodeMapError(raw, i) == 1
        yield _normalize(char), box, unmapped


def read_text_layer(page, width: int, height: int):
    """([Line, ...], None), or (None, the reason to use OCR).

    Both = the lines are good, but OCR is needed as well.
    """
    reason, incomplete = _layout_reasons(page)
    if reason:
        return None, reason
    lines, text, box, gaps, unmapped = [], "", None, [], 0

    def end_line():
        nonlocal text, box, gaps
        if text.strip() and box:
            indent = len(text) - len(text.lstrip())
            lines.append(Line(text.strip(), box, tuple((i - indent, *at) for i, *at in gaps)))
        text, box, gaps = "", None, []

    textpage = page.get_textpage()
    try:
        for item in _read_chars(page, textpage, width, height):
            if item is None:
                end_line()
                continue
            char, at, bad = item
            unmapped += bad
            if not char.isspace() and at:
                # Table cells and columns share a line in the PDF; OCR would report them apart.
                if box and at[0] - box[2] > 2 * max(at[3] - at[1], box[3] - box[1]):
                    end_line()
                if box and at[0] - box[2] >= MIN_GAP:
                    gaps.append((len(text), box[2], at[0]))
                box = (
                    at if box is None
                    else (*map(min, box[:2], at[:2]), *map(max, box[2:], at[2:]))
                )
            text += char
        end_line()
    finally:
        textpage.close()
    # Some PDFs draw the same text twice in the same place.
    lines = list(dict.fromkeys(lines))
    reason = garbled_reason("".join(line.text for line in lines), unmapped)
    return (None, reason) if reason else (lines, incomplete)


class PdfSource:
    """Every pdfium call is made under PaddleX's lock: pdfium is not thread-safe."""

    def __init__(self, data: bytes | Path, max_pages: int, pages: str | None = None):
        """A Path is read while it is used, so the file does not have to fit into RAM."""
        with pdfium_lock:
            self._doc = pdfium.PdfDocument(data)
            try:
                self.total_pages = len(self._doc)
                self._pages = select_pages(pages, self.total_pages)
                if 0 < max_pages < len(self._pages):
                    raise PageError(
                        f"PDF has {self.total_pages} pages, {len(self._pages)} requested; at most "
                        f"{max_pages} per request (OCR_MAX_PAGES). Ask for a part, e.g. "
                        f'"pages": "1-{max_pages}".'
                    )
                self._doc.init_forms()
                # Also finds broken and oversized pages before any inference is done.
                self._sizes = [self._size(i) for i in self._pages]
            except BaseException:
                self._doc.close()
                raise
        self.info = PDFInfo(
            numPages=len(self._sizes),
            pages=[PDFPageInfo(width=w, height=h) for w, h in self._sizes],
        )

    def _size(self, index: int) -> tuple[int, int]:
        page = self._doc[index]
        try:
            size = page.get_size()
        finally:
            page.close()
        scale = serving_utils.get_pdf_render_scale_within_pixel_limit(size, page_index=index + 1)
        return estimate_pdf_render_pixels(size, scale)[:2]

    def __len__(self) -> int:
        """The pages to process; the other methods take an index into these."""
        return len(self._sizes)

    def page_number(self, index: int) -> int:
        """The number of the page in the file, from 1."""
        return self._pages[index] + 1

    def size(self, index: int) -> tuple[int, int]:
        return self._sizes[index]

    def text(self, index: int):
        with pdfium_lock:
            page = self._doc[self._pages[index]]
            try:
                return read_text_layer(page, *self._sizes[index])
            finally:
                page.close()

    def image(self, index: int, zoom: float = 1.0):
        with pdfium_lock:
            page = self._doc[self._pages[index]]
            try:
                return render_pdf_page_to_numpy(
                    page,
                    page_index=self.page_number(index),
                    requested_scale=PDF_RENDER_SCALE * zoom,
                    min_scale=PDF_MIN_RENDER_SCALE,
                    max_pixels=serving_utils.MAX_IMAGE_PIXELS,
                )
            finally:
                page.close()

    def close(self) -> None:
        with pdfium_lock:
            self._doc.close()


class ImageSource:
    """An image file, or the frames of a TIFF."""

    def __init__(self, data: bytes | Path, pages: str | None = None):
        if isinstance(data, Path):
            data = data.read_bytes()
        images, self.info = serving_utils.file_to_images(data, "IMAGE")
        self.total_pages = len(images)
        self._pages = select_pages(pages, self.total_pages)
        self._images = [images[i] for i in self._pages]
        if len(self._images) < self.total_pages:
            chosen = [self.info.pages[i] for i in self._pages]
            self.info = self.info.model_copy(update={"numPages": len(chosen), "pages": chosen})

    def __len__(self) -> int:
        return len(self._images)

    def page_number(self, index: int) -> int:
        return self._pages[index] + 1

    def size(self, index: int) -> tuple[int, int]:
        height, width = self._images[index].shape[:2]
        return width, height

    def text(self, index: int):
        return None, "image"

    def image(self, index: int, zoom: float = 1.0):
        image = self._images[index]
        if zoom == 1.0:
            return image
        return cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)

    def close(self) -> None:
        self._images = []


def open_source(data: bytes | Path, file_type: str, max_pages: int, pages: str | None = None):
    return PdfSource(data, max_pages, pages) if file_type == "PDF" else ImageSource(data, pages)
