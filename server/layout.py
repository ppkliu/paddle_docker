"""Layout and table recognition: PaddleX's PP-StructureV3 with this service's OCR models."""

import copy
import logging
import re

from paddlex.inference.pipelines import load_pipeline_config
from tables import ruled_table

log = logging.getLogger("ocr-serve")

# Pictures are cut out of the page by PP-StructureV3 but not returned by this service.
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


def read_ruled_tables(item) -> None:
    """Replace the predicted tables by those read from their ruling lines, where possible."""
    ocr = item["overall_ocr_res"]
    image = item["doc_preprocessor_res"]["output_img"]
    for block in item["parsing_res_list"]:
        if block.label == "table":
            try:
                table = ruled_table(image, block.bbox, ocr["rec_texts"], ocr["rec_boxes"])
            except Exception:  # the prediction is still there
                log.warning("reading a ruled table failed", exc_info=True)
                continue
            block.content = table or block.content


def markdown_of(item) -> str:
    text = _PICTURE.sub("", item._to_markdown(pretty=False)["markdown_texts"])
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def blocks_of(item) -> list[dict]:
    """The parts of the page in reading order; the text of a table is HTML."""
    return [
        {"type": b.label, "text": b.content or "", "box": [int(v) for v in b.bbox]}
        for b in item["parsing_res_list"]
    ]


def ocr_result(item) -> dict:
    """What /ocr returns for a page, from the OCR done inside PP-StructureV3."""
    result = item.json["res"]
    ocr = {k: v for k, v in result["overall_ocr_res"].items() if k != "rec_labels"}
    if "doc_preprocessor_res" in result:
        ocr["doc_preprocessor_res"] = result["doc_preprocessor_res"]
    return ocr
