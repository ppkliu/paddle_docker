"""Layout and table recognition: PaddleX's PP-StructureV3 with this service's OCR models."""

import base64
import copy
import io
import logging
import re

import numpy as np
from merge_text import merge, pieces_of, polygons
from paddlex.inference.pipelines import load_pipeline_config
from paddlex.inference.pipelines.ocr.result import OCRResult
from tables import CONTRAST, ruled_table

log = logging.getLogger("ocr-serve")

PICTURE_QUALITY = 90
TEXT_SOURCE = "text_source"  # in the OCR result; missing = OCR

# Pictures are left out unless they are asked for.
_PICTURE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\b[^>]*>|<div[^>]*>\s*</div>")
_OCR_OPTIONS = (
    "use_doc_orientation_classify",
    "use_doc_unwarping",
    "use_textline_orientation",
    "text_det_limit_side_len",
    "text_det_limit_type",
    "text_det_thresh",
    "text_det_box_thresh",
    "text_det_unclip_ratio",
    "text_rec_score_thresh",
)


def require_packages() -> None:
    from paddlex.utils.deps import is_extra_available

    if not is_extra_available("ocr"):
        raise SystemExit("OCR_LAYOUT=1 needs an image built with INSTALL_LAYOUT=1")


def layout_config(ocr_config) -> dict:
    """PP-StructureV3 without formulas, seals and charts, reading text as /ocr does."""
    config = load_pipeline_config("PP-StructureV3")
    ocr = copy.deepcopy({k: v for k, v in ocr_config.items() if k not in ("SubPipelines", "Serving")})
    ocr["use_doc_preprocessor"] = False  # done once, for the whole page
    config.update(
        batch_size=1,
        use_doc_preprocessor=ocr_config.get("use_doc_preprocessor", False),
        use_formula_recognition=False,
        use_seal_recognition=False,
        use_chart_recognition=False,
    )
    config["SubModules"].pop("ChartRecognition", None)
    parts = config["SubPipelines"]
    parts.pop("SealRecognition", None)
    parts.pop("FormulaRecognition", None)
    parts["DocPreprocessor"] = copy.deepcopy(ocr_config["SubPipelines"]["DocPreprocessor"])
    parts["GeneralOCR"] = ocr
    parts["TableRecognition"]["SubPipelines"]["GeneralOCR"] = copy.deepcopy(ocr)
    return config


def layout_options(options: dict) -> dict:
    return {k: options[k] for k in _OCR_OPTIONS if k in options}


def is_sideways(lines) -> bool:
    """Whether most of the text runs up or down the page; OCR turns such a page first."""
    long = [line[1] for line in lines if len(line[0]) >= 5]
    return 2 * sum(y1 - y0 > x1 - x0 for x0, y0, x1, y1 in long) > len(long)


def split_at_rules(image, lines) -> list[tuple]:
    """[(text, box)], with the lines cut at vertical ruling lines and at wide gaps.

    Cells that are close together, also those of two tables side by side, can be one line in
    the PDF. A text across two cells belongs to neither, and would be missing from the table.
    """
    pieces = []
    for text, box, *gaps in lines:
        x0, y0, x1, y1 = box
        start, left = 0, x0
        beyond = max(2, (y1 - y0) // 3)  # a ruling line is taller than the text, a letter is not
        for index, gap_left, gap_right in gaps[0] if gaps else ():
            area = image[max(0, y0 - beyond) : y1 + beyond, max(0, gap_left) : gap_right].astype(np.int16)
            # Words are less than the height of the line apart, also in justified text.
            wide = gap_right - gap_left > y1 - y0
            if wide or (area.size and _has_rule(area)):
                piece = text[start:index].strip()
                if wide and text[index - 1].isspace():
                    piece += " "  # outside a table the pieces are joined again: "1. Title"
                pieces.append((piece, (left, y0, gap_left, y1)))
                start, left = index, gap_right
        pieces.append((text[start:].strip(), (left, y0, x1, y1)))
    return pieces


def _has_rule(gap) -> bool:
    """Whether one column of this empty area differs from the rest over its whole height."""
    grey = gap.mean(axis=2) if gap.ndim == 3 else gap
    return bool((np.abs(grey - np.median(grey)) > CONTRAST).all(axis=0).any())


class _PageText:
    """Stands in for the OCR inside PP-StructureV3, for a page whose text is already known."""

    def __init__(self, ocr):
        self._ocr = ocr
        self.lines = None  # the text layer of the page being processed; None = use OCR
        self.complete = True  # whether the text layer has all of the text

    def __getattr__(self, name):
        return getattr(self._ocr, name)

    def __call__(self, images, **options):
        if self.lines is None:
            yield from self._ocr(images, **options)
            return
        lines = [(*line, 1.0) for line in split_at_rules(images[0], self.lines)]
        if not self.complete:
            read = next(iter(self._ocr(images, **options)))
            lines = merge(images[0], lines, pieces_of(read))
            if lines is None:
                yield read
                return
        # PP-StructureV3 changes the lists, so none of them may be shared.
        boxes = np.array([box for _, box, _ in lines], dtype=np.int32)
        polys = polygons(boxes)
        yield OCRResult({
            "input_path": None,
            "page_index": None,
            "doc_preprocessor_res": {"output_img": images[0]},
            "model_settings": {"use_doc_preprocessor": False, "use_textline_orientation": False},
            "text_det_params": {},
            "text_type": "general",
            "text_rec_score_thresh": 0.0,
            "return_word_box": False,
            "dt_polys": list(polys),
            "rec_polys": list(polys),
            "rec_boxes": boxes,
            "rec_texts": [text for text, _, _ in lines],
            "rec_scores": [score for _, _, score in lines],
            "vis_fonts": [],
            TEXT_SOURCE: "textLayer" if self.complete else "mixed",
        })


class LayoutPipeline:
    """PP-StructureV3 that can be given the text of a page instead of recognizing it."""

    def __init__(self, pipeline):
        self._pipeline = pipeline
        inner = pipeline._pipeline
        self._text = inner.general_ocr_pipeline = _PageText(inner.general_ocr_pipeline)

    def predict(self, images, text_lines=None, complete=True, **options):
        if text_lines is not None:
            # The boxes of the lines are positions on the page as it is.
            options.update(use_doc_orientation_classify=False, use_doc_unwarping=False)
        self._text.lines, self._text.complete = text_lines, complete
        try:
            yield from self._pipeline.predict(images, **options)
        finally:
            self._text.lines = None


def read_ruled_tables(item, tight: bool = False) -> None:
    """Replace the predicted tables by those read from their ruling lines, where possible."""
    ocr = item["overall_ocr_res"]
    image = item["doc_preprocessor_res"]["output_img"]
    for block in item["parsing_res_list"]:
        if block.label == "table":
            try:
                table = ruled_table(image, block.bbox, ocr["rec_texts"], ocr["rec_boxes"], tight)
            except Exception:  # the prediction is still there
                log.warning("reading a ruled table failed", exc_info=True)
                continue
            block.content = table or block.content


def markdown_of(item, pictures: bool = False) -> tuple[str, dict[str, str]]:
    """(markdown, {path in the markdown: JPEG as base64}); no pictures unless asked for."""
    markdown = item._to_markdown(pretty=False)
    text, images = markdown["markdown_texts"], {}
    if pictures:
        # Tables are cut out as well; only what the markdown refers to is returned.
        images = {
            path: _jpeg(image) for path, image in markdown["markdown_images"].items() if path in text
        }
    else:
        text = _PICTURE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip(), images


def _jpeg(image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=PICTURE_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode()


def blocks_of(item) -> list[dict]:
    """The parts of the page in reading order; the text of a table is HTML."""
    return [
        {"type": b.label, "text": b.content or "", "box": [int(v) for v in b.bbox]}
        for b in item["parsing_res_list"]
    ]


def ocr_result(item) -> dict:
    """What /ocr returns for a page, from the OCR done inside PP-StructureV3."""
    result = item.json["res"]
    ocr = {k: v for k, v in result["overall_ocr_res"].items() if k not in ("rec_labels", TEXT_SOURCE)}
    if "doc_preprocessor_res" in result:
        ocr["doc_preprocessor_res"] = result["doc_preprocessor_res"]
    return ocr
