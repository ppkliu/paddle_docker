"""OCR serving entry point.

Same as `paddlex --serve --pipeline <config>`, plus GPU memory reclamation:
Paddle keeps freed GPU memory in its allocator cache, so VRAM stays at the
historical peak after a large document. When OCR_RELEASE_MEMORY is on, every
request ends by shrinking each predictor's memory pool and emptying Paddle's
CUDA cache. This runs inside PaddleX's serial worker thread, after the
pipeline call has finished, so it never overlaps with inference.

It also removes PaddleX's silent page cap: the OCR app reads at most
`max_num_input_imgs` pages (default 10) and drops the rest with errorCode 0.
Here every page is read, and a PDF with more than OCR_MAX_PAGES pages is
rejected with 422 instead of being truncated.
"""

import argparse
import gc
import logging
import os
import time

from paddlex import create_pipeline
from paddlex.inference.pipelines import load_pipeline_config
from paddlex.inference.serving.basic_serving import create_pipeline_app, run_server

log = logging.getLogger("ocr-serve")


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _find_predictors():
    """Collect the Paddle Inference predictors the pipeline created."""
    try:
        from paddlex.inference.models.runners.paddle_static.runner import (
            PaddleStaticRunner,
        )
    except ImportError:
        log.warning("PaddleStaticRunner not found; only the CUDA cache will be emptied")
        return []
    return [
        obj.predictor
        for obj in gc.get_objects()
        if isinstance(obj, PaddleStaticRunner) and getattr(obj, "predictor", None)
    ]


def _load_malloc_trim():
    """glibc keeps freed heap pages, so RAM stays at the peak; malloc_trim returns them."""
    try:
        import ctypes

        return ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        return None


def _make_releaser(predictors):
    import paddle

    use_cuda = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    malloc_trim = _load_malloc_trim()

    def release():
        start = time.perf_counter()
        for predictor in predictors:
            try:
                predictor.try_shrink_memory()
            except Exception:  # a failed shrink must never fail the request
                log.debug("try_shrink_memory failed", exc_info=True)
        gc.collect()
        if use_cuda:
            paddle.device.cuda.empty_cache()
        if malloc_trim is not None:
            malloc_trim(0)
        log.debug("memory released in %.1f ms", (time.perf_counter() - start) * 1000)

    return release


def _wrap_predict(pipeline, release):
    original = pipeline.predict

    def predict(*args, **kwargs):
        try:
            yield from original(*args, **kwargs)
        finally:
            release()

    pipeline.predict = predict


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _apply_page_limit(config, max_pages: int) -> None:
    """Read every PDF page; reject (422) PDFs longer than max_pages (0 = no limit)."""
    serving = config.get("Serving") or {}
    extra = dict(serving.get("extra") or {})
    extra["max_num_input_imgs"] = None  # None = no truncation
    serving["extra"] = extra
    config["Serving"] = serving
    if max_pages <= 0:
        return

    import pypdfium2 as pdfium
    from paddlex.inference.serving.infra import utils as serving_utils

    original = serving_utils.read_pdf

    def read_pdf(bytes_, max_num_imgs=None):
        doc = pdfium.PdfDocument(bytes_)
        try:
            pages = len(doc)
        finally:
            doc.close()
        if pages > max_pages:
            # ImageTooLargeError is the one error the OCR app turns into a 422 with our message
            raise serving_utils.ImageTooLargeError(
                f"PDF has {pages} pages; at most {max_pages} per request (OCR_MAX_PAGES). "
                "Split the file and send the parts."
            )
        return original(bytes_, max_num_imgs=max_num_imgs)

    serving_utils.read_pdf = read_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pipeline", default=os.environ.get("OCR_PIPELINE_CONFIG", "OCR"))
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8866)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[ocr-serve] %(message)s")

    config = load_pipeline_config(args.pipeline)
    pipeline = create_pipeline(config=config, device=args.device)
    log.info("pipeline config: %s, device: %s", args.pipeline, args.device)

    if _env_flag("OCR_RELEASE_MEMORY", True):
        predictors = _find_predictors()
        _wrap_predict(pipeline, _make_releaser(predictors))
        log.info("memory release after each request: on (%d predictors)", len(predictors))
    else:
        log.info("memory release after each request: off")

    max_pages = _env_int("OCR_MAX_PAGES", 100)
    _apply_page_limit(config, max_pages)
    log.info("max PDF pages per request: %s", max_pages if max_pages > 0 else "unlimited")

    app = create_pipeline_app(pipeline, config)
    run_server(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
