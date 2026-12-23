"""OCR serving entry point.

Same as `paddlex --serve --pipeline <config>`, plus GPU memory reclamation:
Paddle keeps freed GPU memory in its allocator cache, so VRAM stays at the
historical peak after a large document. When OCR_RELEASE_MEMORY is on, every
request ends by shrinking each predictor's memory pool and emptying Paddle's
CUDA cache. This runs inside PaddleX's serial worker thread, after the
pipeline call has finished, so it never overlaps with inference.

RAM is reclaimed too: PaddleX's worker thread no longer keeps the last request's
pages and results alive while idle, and once each response has been sent a full gc
pass and malloc_trim return the freed memory to the OS.

After OCR_IDLE_UNLOAD_SECONDS without a request (default 600, 0 = never) the models are
unloaded, and the next request loads them again before it is processed.

It also removes PaddleX's silent page cap: the OCR app reads at most
`max_num_input_imgs` pages (default 10) and drops the rest with errorCode 0.
Here every page is read, and a PDF with more than OCR_MAX_PAGES pages is
rejected with 422 instead of being truncated.
"""

import argparse
import asyncio
import copy
import gc
import logging
import os
import queue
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


class _ManagedPipeline:
    """Pipeline that releases memory after each call and can be unloaded and reloaded.

    PaddleX's app only ever calls `predict`, so the real pipeline can be dropped while the
    service is idle and rebuilt by the next call. predict and unload must run in the same
    thread (PaddleX's serial worker): that is what keeps an unload from hitting a running
    inference, and it is why there is no lock here.
    """

    def __init__(self, factory, release_memory: bool):
        self._factory = factory
        self._release_memory = release_memory
        self._pipeline = None
        self._release = None
        self.load()  # load at startup, so a bad config or a missing model fails right away

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        start = time.perf_counter()
        pipeline = self._factory()
        # Only this pipeline's predictors exist now: the previous ones went with unload().
        self._release = _make_releaser(_find_predictors())
        self._pipeline = pipeline
        log.info("models loaded in %.1f s", time.perf_counter() - start)

    def unload(self) -> None:
        # The releaser holds the predictors, so both references have to go.
        self._pipeline = None
        self._release = None
        _make_releaser([])()

    def predict(self, *args, **kwargs):
        if not self.loaded:
            self.load()
        try:
            yield from self._pipeline.predict(*args, **kwargs)
        finally:
            if self._release_memory:
                self._release()


def _patch_worker(pipeline: _ManagedPipeline, idle_seconds: int) -> None:
    """Replace the loop of PaddleX's serial worker thread. Two changes:

    1. It does not hold the last request's data while idle.
    2. It unloads the models after idle_seconds without a request (0 = never). Doing this
       here, not in a timer thread, means an unload can never overlap an inference.

    PipelineWrapper._worker keeps `item`, `args` and `result` as locals until the next
    request arrives, so the rendered pages and results of the last request (about 1.3 GiB
    for 30 A4 pages) stay alive for as long as the service is idle. This copy of the loop
    drops them as soon as the result has been handed to the event loop.
    """
    from paddlex.inference.serving.basic_serving import _app

    def _worker(self):
        assert self._queue is not None
        while not self._closed:
            try:
                timeout = idle_seconds if idle_seconds > 0 and pipeline.loaded else None
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                try:
                    pipeline.unload()
                    log.info("idle for %d s: models unloaded", idle_seconds)
                except Exception:  # the worker thread must survive, or every request hangs
                    log.exception("unloading the models failed")
                continue
            if item is None:
                break
            func, args, kwargs, fut = item
            item = None
            result = None
            try:
                result = func(*args, **kwargs)
                self._loop.call_soon_threadsafe(fut.set_result, result)
            except Exception as e:
                self._loop.call_soon_threadsafe(fut.set_exception, e)
            finally:
                self._queue.task_done()
                func = args = kwargs = fut = result = None

    if not hasattr(_app.PipelineWrapper, "_worker"):
        log.warning("PipelineWrapper._worker not found; idle memory may stay high")
        return
    if not _app.SERVING_SERIAL_PIPELINE_CALLS:
        log.warning("serial pipeline calls are off: models will not be unloaded when idle")
        return
    _app.PipelineWrapper._worker = _worker
    log.info("unload models when idle: %s", f"after {idle_seconds} s" if idle_seconds > 0 else "off")


class _TrimAfterResponse:
    """ASGI middleware: after a response has been sent, collect garbage and trim the heap.

    The release inside predict runs before the HTTP handler drops its references to the
    decoded file, the rendered page images and the results. Those objects sit in reference
    cycles, so they are freed only by a full gc pass, which Python rarely runs on its own:
    without this, a 30-page request leaves about 1.4 GiB of RAM held until the next one.
    It runs after the response is sent, so it adds no latency, and in a worker thread,
    because gc and malloc_trim are safe while the next request is being inferred.
    """

    def __init__(self, app, trim):
        self.app = app
        self.trim = trim

    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)
        if scope["type"] == "http" and scope.get("method") == "POST":
            await asyncio.get_running_loop().run_in_executor(None, self.trim)


def _post_response_trim():
    malloc_trim = _load_malloc_trim()

    def trim():
        gc.collect()
        if malloc_trim is not None:
            malloc_trim(0)

    return trim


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
    log.info("pipeline config: %s, device: %s", args.pipeline, args.device)
    release_memory = _env_flag("OCR_RELEASE_MEMORY", True)
    pipeline = _ManagedPipeline(
        lambda: create_pipeline(config=copy.deepcopy(config), device=args.device), release_memory
    )
    log.info("memory release after each request: %s", "on" if release_memory else "off")

    max_pages = _env_int("OCR_MAX_PAGES", 100)
    _apply_page_limit(config, max_pages)
    log.info("max PDF pages per request: %s", max_pages if max_pages > 0 else "unlimited")

    _patch_worker(pipeline, _env_int("OCR_IDLE_UNLOAD_SECONDS", 600))
    app = create_pipeline_app(pipeline, config)
    if release_memory:
        app.add_middleware(_TrimAfterResponse, trim=_post_response_trim())
    run_server(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
