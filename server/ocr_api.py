"""POST /ocr: PaddleX's request and response, processed one page at a time.

Compared with PaddleX's own handler:

- Pages are prepared and post-processed while the GPU works on another page, and a page's
  image is dropped as soon as the page is done.
- Selected pages can be processed instead of the whole file (pages).
- A PDF page with a trustworthy text layer is read directly (useTextLayer); with layout, only
  the layout and the tables are recognized and the text still comes from the PDF. If the page
  also has large pictures, stamps or drawings, OCR adds the text that is only in those.
- A page with too much low-confidence text is run again at a higher resolution, and is marked
  needsReview if that does not help (retryLowConfidence).
- Lines can be joined into paragraphs (mergeLines), or the page can go through layout and
  table recognition and come back as markdown (layout), with its pictures (returnImages).
- The same file with the same options is answered from memory (useCache).
"""

import base64
import dataclasses
import hashlib
import json
import logging
import threading
import zlib
from collections import OrderedDict
from typing import Dict, List, Literal, Optional

import numpy as np
from documents import open_source
from fastapi import HTTPException
from layout import (
    TEXT_SOURCE,
    blocks_of,
    is_sideways,
    layout_options,
    markdown_of,
    ocr_result,
    read_ruled_tables,
)
from merge_text import merge, pieces_of
from paddlex.inference.serving.basic_serving._app import primary_operation
from paddlex.inference.serving.basic_serving._pipeline_apps._common import common
from paddlex.inference.serving.basic_serving._pipeline_apps._common import ocr as ocr_common
from paddlex.inference.serving.infra import utils as serving_utils
from paddlex.inference.serving.infra.models import AIStudioResultResponse
from paddlex.inference.serving.schemas.ocr import (
    INFER_ENDPOINT,
    InferRequest,
    InferResult,
    OCRResult,
)
from paragraphs import merge_lines

log = logging.getLogger("ocr-serve")

LOW_SCORE = 0.8  # a line below this is low confidence
RETRY_DET_SIDE = 2560
RETRY_ZOOM = 2.0
RETRY_MAX_SIDE = 7000  # an enlarged page may not get longer than this


class Request(InferRequest):
    # None = the server default
    useTextLayer: Optional[bool] = None
    retryLowConfidence: Optional[bool] = None
    useCache: Optional[bool] = None
    pages: Optional[str] = None  # e.g. "1-5,8"; None = all
    mergeLines: bool = False
    layout: bool = False
    returnImages: bool = False  # with layout: the pictures in the markdown


class Page(OCRResult):
    page: int  # in the file, from 1
    textSource: Literal["ocr", "textLayer", "mixed"]  # mixed = the text layer, completed by OCR
    confidence: Optional[float] = None
    lowConfidenceRatio: Optional[float] = None
    retried: bool = False
    needsReview: bool = False
    paragraphs: Optional[List[str]] = None
    markdown: Optional[str] = None
    blocks: Optional[List[dict]] = None
    images: Optional[Dict[str, str]] = None  # {path in this page's markdown: JPEG as base64}


class Result(InferResult):
    ocrResults: List[Page]
    totalPages: int  # in the file; dataInfo covers the pages that were processed
    cached: bool = False


@dataclasses.dataclass
class Settings:
    max_pages: int = 100
    text_layer: bool = True
    retry_ratio: float = 0.02  # share of low-confidence text that triggers a retry; 0 = off
    cache_mb: int = 64  # 0 = off
    max_file_mb: int = 100  # 0 = no limit


class ResultCache:
    """Least recently used results, compressed, within a memory limit. Lost on restart."""

    def __init__(self, max_bytes: int):
        self._max = max_bytes
        self._items: OrderedDict[str, bytes] = OrderedDict()
        self._bytes = self._hits = self._misses = 0
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._max > 0

    @staticmethod
    def key(data: bytes, options: dict) -> str:
        digest = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
        digest.update(b"\0")
        digest.update(data)
        return digest.hexdigest()

    def get(self, key: str, count_miss: bool = True) -> Optional[dict]:
        with self._lock:
            packed = self._items.get(key)
            if packed is None:
                self._misses += count_miss
                return None
            self._items.move_to_end(key)
            self._hits += 1
        return json.loads(zlib.decompress(packed))

    def put(self, key: str, value: dict) -> None:
        packed = zlib.compress(json.dumps(value).encode(), 1)
        if len(packed) > self._max:
            return
        with self._lock:
            self._bytes += len(packed) - len(self._items.pop(key, b""))
            self._items[key] = packed
            while self._bytes > self._max:
                self._bytes -= len(self._items.popitem(last=False)[1])

    def status(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._items),
                "bytes": self._bytes,
                "maxBytes": self._max,
                "hits": self._hits,
                "misses": self._misses,
            }


def score(texts, scores) -> tuple[Optional[float], Optional[float]]:
    """(mean confidence, share of text in low-confidence lines), weighted by text length."""
    weights = [len(text) for text in texts]
    total = sum(weights)
    if not total:
        return None, None
    mean = sum(w * s for w, s in zip(weights, scores)) / total
    low = sum(w for w, s in zip(weights, scores) if s < LOW_SCORE) / total
    return float(mean), float(low)


def is_better(new, old) -> bool:
    """Whether to keep the retry: more confident, and not because it lost text."""
    chars = [sum(map(len, item["rec_texts"])) for item in (new, old)]
    means = [score(item["rec_texts"], item["rec_scores"])[0] for item in (new, old)]
    return means[0] is not None and means[0] > means[1] and chars[0] >= 0.9 * chars[1]


# Everything in the result that is a position on the page.
_POSITIONS = ("dt_polys", "rec_polys", "rec_boxes", "text_word_boxes")


def _unzoom(value, zoom: float):
    if isinstance(value, list):
        return [_unzoom(v, zoom) for v in value]
    return int(round(value / zoom))


def text_layer_result(lines, scores=None) -> dict:
    """The fields of an OCR result, for text read from the PDF."""
    boxes = [list(line[1]) for line in lines]
    polys = [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]] for x0, y0, x1, y1 in boxes]
    return {
        "model_settings": {"use_doc_preprocessor": False, "use_textline_orientation": False},
        "dt_polys": polys,
        "text_type": "general",
        "return_word_box": False,
        "rec_texts": [line[0] for line in lines],
        "rec_scores": scores or [1.0] * len(lines),
        "rec_polys": polys,
        "rec_boxes": boxes,
    }


def _checked(item):
    if item is not None and set(item) == {"error"}:  # how PaddleX reports options that the loaded models cannot serve
        raise HTTPException(status_code=500, detail=item["error"])
    return item


def recognize(pipeline, source, index, image, options, retry_ratio):
    """OCR one page: (result, zoom of its coordinates, page fields for the response)."""
    item = _checked(pipeline.predict(image, **options))
    low = _confidence(item)["lowConfidenceRatio"]
    zoom, retried = 1.0, False
    if retry_ratio > 0 and low is not None and low >= retry_ratio:
        retried = True
        wanted = RETRY_ZOOM if max(image.shape[:2]) * RETRY_ZOOM <= RETRY_MAX_SIDE else 1.0
        larger = source.image(index, wanted)
        side = max(RETRY_DET_SIDE, options.get("text_det_limit_side_len") or 0)
        # A larger page needs more VRAM; running out here must not move the service to the CPU.
        second = _checked(
            pipeline.try_predict(larger, **{**options, "text_det_limit_side_len": side})
        )
        if second is not None and is_better(second, item):
            # The pixel limit may have reduced the zoom that was asked for.
            item, zoom = second, larger.shape[1] / image.shape[1]
    fields = {"textSource": "ocr", "retried": retried, **_confidence(item, retry_ratio)}
    return item, zoom, fields


@dataclasses.dataclass
class Task:
    """What to do with every page of a request."""

    options: dict
    use_text: bool = False
    retry_ratio: float = 0
    merge_lines: bool = False
    layout: bool = False
    return_images: bool = False


def recognize_rest(pipeline, source, index, image, lines, options, retry_ratio):
    """A page whose text layer may be incomplete: (result, page fields)."""
    # The positions in the text layer are those of the page as it is.
    options = {**options, "use_doc_orientation_classify": False, "use_doc_unwarping": False}
    item, zoom, fields = recognize(pipeline, source, index, image, options, retry_ratio)
    result = _page_result(item, zoom)
    pieces = merge(image, lines, pieces_of(result))
    if pieces is None:
        log.info("page %d: the text layer differs from the page", source.page_number(index))
        return result, fields
    result = text_layer_result(pieces, [piece.score for piece in pieces])
    return result, {**fields, **_confidence(result, retry_ratio), "textSource": "mixed"}


def _page_result(item, zoom: float) -> dict:
    result = item.json["res"]
    if zoom != 1.0:
        result.update({k: _unzoom(result[k], zoom) for k in _POSITIONS if k in result})
    return result


def _confidence(result, retry_ratio: float = 0) -> dict:
    mean, low = score(result["rec_texts"], result["rec_scores"])
    return {
        "confidence": mean,
        "lowConfidenceRatio": low,
        "needsReview": low is not None and low >= (retry_ratio or Settings.retry_ratio),
    }


def analyze(pipeline, image, options, lines=None, pictures=False, complete=True):
    """Layout of one page: (OCR item for drawing, OCR result, page fields).

    The text is recognized, or taken from `lines` when the PDF has it. OCR adds what is
    missing if they are not complete.
    """
    item = _checked(
        pipeline.predict(image, text_lines=lines, complete=complete, **layout_options(options))
    )
    origin = item["overall_ocr_res"].get(TEXT_SOURCE, "ocr")
    read_ruled_tables(item, tight=origin == "textLayer")
    result = ocr_result(item)
    fields = {"textSource": origin}
    if origin != "textLayer":
        fields.update(_confidence(result))
    markdown, images = markdown_of(item, pictures)
    fields.update(markdown=markdown, blocks=blocks_of(item))
    if pictures:
        fields["images"] = images
    return item["overall_ocr_res"], result, fields


def process_page(pipeline, source, index: int, task: Task, draw=None) -> dict:
    image = None
    try:
        lines, reason = source.text(index) if task.use_text else (None, None)
        if lines and task.layout and is_sideways(lines):
            lines, reason = None, "sideways text"
        if lines is None or reason or task.layout:
            image = source.image(index)
    except Exception as e:
        number = source.page_number(index)
        log.warning("cannot read page %d: %s", number, e)
        raise HTTPException(422, f"Page {number} cannot be read") from e
    if lines is not None and not reason and not task.layout:
        result, images = text_layer_result(lines), {}
        fields = {"textSource": "textLayer"}
    else:
        if reason:
            log.debug("page %d: OCR (%s)", source.page_number(index), reason)
        if task.layout:
            item, result, fields = analyze(
                pipeline, image, task.options, lines, task.return_images, complete=not reason
            )
        elif lines is not None:
            item = None  # only drawn when the text layer is not used
            result, fields = recognize_rest(
                pipeline, source, index, image, lines, task.options, task.retry_ratio
            )
        else:
            item, zoom, fields = recognize(
                pipeline, source, index, image, task.options, task.retry_ratio
            )
            result = _page_result(item, zoom)
        result = common.prune_result(result)
        images = draw(index, image, item) if draw else {}
    page = {"page": source.page_number(index), "prunedResult": result, **images, **fields}
    if task.merge_lines:
        page["paragraphs"] = merge_lines(result["rec_texts"], result["rec_boxes"])
    return page


def process(pipeline, source, task: Task, draw=None) -> list[dict]:
    """All pages, in order. Called in the inference thread."""
    return pipeline.run(lambda i: process_page(pipeline, source, i, task, draw), len(source))


async def read_file(file: str, session, max_bytes: int) -> bytes:
    """The decoded file, or the file behind a URL, up to max_bytes (0 = no limit)."""
    if serving_utils.is_url(file):
        data = bytearray()
        async with session.get(file) as response:
            response.raise_for_status()
            async for chunk in response.content.iter_chunked(1 << 20):
                data += chunk
                if 0 < max_bytes < len(data):
                    break
        data = bytes(data)
    else:
        data = await serving_utils.call_async(base64.b64decode, file)
    if 0 < max_bytes < len(data):
        raise HTTPException(413, f"File is larger than {max_bytes >> 20} MB (OCR_MAX_FILE_MB)")
    return data


def choose(value, default):
    return default if value is None else value


def _pipeline_options(request: Request) -> dict:
    return {
        "use_doc_orientation_classify": request.useDocOrientationClassify,
        "use_doc_unwarping": request.useDocUnwarping,
        "use_textline_orientation": request.useTextlineOrientation,
        "text_det_limit_side_len": request.textDetLimitSideLen,
        "text_det_limit_type": request.textDetLimitType,
        "text_det_thresh": request.textDetThresh,
        "text_det_box_thresh": request.textDetBoxThresh,
        "text_det_unclip_ratio": request.textDetUnclipRatio,
        "text_rec_score_thresh": request.textRecScoreThresh,
        "return_word_box": request.returnWordBox,
    }


def make_task(request: Request, settings: Settings, layout: bool, visualize: bool = False) -> Task:
    """What a request asks for. layout: whether this server has layout recognition."""
    if request.layout and not layout:
        raise HTTPException(422, "Layout recognition is off on this server (OCR_LAYOUT)")
    retry = choose(request.retryLowConfidence, settings.retry_ratio > 0) and not request.layout
    # The text layer has no word boxes and no drawing.
    plain = not visualize and not request.returnWordBox
    return Task(
        options=_pipeline_options(request),
        use_text=choose(request.useTextLayer, settings.text_layer) and plain,
        retry_ratio=(settings.retry_ratio or Settings.retry_ratio) if retry else 0,
        merge_lines=request.mergeLines,
        layout=request.layout,
        return_images=request.returnImages and request.layout,
    )


def _drawer(ctx, log_id):
    """The images of a visualize request, as PaddleX's handler returns them."""
    names = {
        "ocr_img": "ocrImage",
        "doc_preprocessing_img": "docPreprocessingImage",
        "input_img": "inputImage",
    }

    def draw(index: int, image: np.ndarray, item) -> dict:
        drawn = item.img
        images = {"input_img": image, "ocr_img": drawn["ocr_res_img"]}
        if "preprocessed_img" in drawn:
            images["doc_preprocessing_img"] = drawn["preprocessed_img"]
        encoded = common.postprocess_images(
            images,
            log_id,
            filename_template=f"{{key}}_{index}.jpg",
            file_storage=ctx.extra["file_storage"],
            return_urls=ctx.extra["return_urls"],
            url_expires_in=ctx.extra["url_expires_in"],
            max_img_size=ctx.extra["max_output_img_size"],
        )
        return {names[key]: value for key, value in encoded.items()}

    return draw


def install(app, pipeline, settings: Settings, layout_pipeline=None) -> ResultCache:
    """Replace PaddleX's /ocr route in its app."""
    ctx = app.state.context
    cache = ResultCache(settings.cache_mb << 20)
    before = len(app.router.routes)
    app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", "") != INFER_ENDPOINT]
    if len(app.router.routes) != before - 1:
        raise RuntimeError("PaddleX internals changed: its /ocr route was not found")

    @primary_operation(app, INFER_ENDPOINT, "infer")
    async def _infer(request: Request) -> AIStudioResultResponse[Result]:
        log_id = request.logId or serving_utils.generate_log_id()
        visualize = choose(request.visualize, ctx.config.visualize)
        task = make_task(request, settings, layout_pipeline is not None, visualize)
        file_type = ocr_common.get_file_type(request)
        try:
            data = await read_file(request.file, ctx.aiohttp_session, settings.max_file_mb << 20)
        except HTTPException:
            raise
        except Exception as e:
            log.warning("cannot read the input file: %s", type(e).__name__)
            raise HTTPException(status_code=422, detail="Invalid input file") from e

        key = None
        if cache.enabled and choose(request.useCache, True) and not visualize:
            identity = {**dataclasses.asdict(task), "type": file_type, "pages": request.pages}
            key = await serving_utils.call_async(cache.key, data, identity)

        def open_file():
            try:
                return open_source(data, file_type, settings.max_pages, request.pages)
            except serving_utils.ImageTooLargeError as e:
                raise HTTPException(status_code=422, detail=str(e)) from e
            except Exception as e:
                log.warning("cannot open the input file: %s", e)
                raise HTTPException(status_code=422, detail="Invalid input file") from e

        def run(source):
            try:
                # The same file may have been finished while this request was queued.
                found = cache.get(key, count_miss=False) if key else None
                if found:
                    return found, True
                draw = _drawer(ctx, log_id) if visualize else None
                pages = process(layout_pipeline if task.layout else pipeline, source, task, draw)
                value = {
                    "ocrResults": pages,
                    "dataInfo": source.info.model_dump(),
                    "totalPages": source.total_pages,
                }
                if key:
                    cache.put(key, value)
                return value, False
            finally:
                source.close()

        value, cached = (cache.get(key) if key else None), True
        if value is None:
            source = await serving_utils.call_async(open_file)
            value, cached = await ctx.pipeline.call(run, source)
        return AIStudioResultResponse[Result](logId=log_id, result=Result(**value, cached=cached))

    return cache
