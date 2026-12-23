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

On a GPU, detection and recognition run in FP16 (OCR_PRECISION), and the per-character
argmax of recognition runs on the GPU (OCR_DEVICE_ARGMAX). OCR_DEVICE selects gpu or cpu;
select-gpu.sh resolves "auto" before this program starts.
With auto, a GPU failure moves the service to the CPU and the failed request is run again
there; GET /status shows the device in use.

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
import re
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
            try:
                paddle.device.cuda.empty_cache()
            except Exception:  # a broken GPU must not stop the fallback to the CPU
                log.debug("empty_cache failed", exc_info=True)
        if malloc_trim is not None:
            malloc_trim(0)
        log.debug("memory released in %.1f ms", (time.perf_counter() - start) * 1000)

    return release


def _config_for(config, device: str, precision: str):
    """A copy of the config for one device; create_pipeline may modify what it is given."""
    config = copy.deepcopy(config)
    if device.startswith("gpu"):
        if precision == "fp16":
            _set_fp16(config)
    else:
        # A GPU run_mode from the yaml would switch oneDNN off, or fail, on a CPU.
        for module in config.get("SubModules", {}).values():
            engine_config = module.get("engine_config") or {}
            if str(engine_config.get("run_mode", "")).startswith(("paddle_fp16", "trt")):
                module["engine_config"] = {
                    k: v for k, v in engine_config.items() if k != "run_mode"
                }
    return config


def _resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if requested in ("gpu", ""):
        return "gpu:0"
    if requested == "auto":  # only when select-gpu.sh was bypassed
        import paddle

        return "gpu:0" if paddle.device.cuda.device_count() > 0 else "cpu"
    raise SystemExit(f"OCR_DEVICE must be auto, gpu or cpu, not {requested!r}")


def _set_fp16(config) -> None:
    """Run detection and recognition in FP16; a run_mode set in the yaml wins."""
    for name in ("TextDetection", "TextRecognition"):
        module = config.get("SubModules", {}).get(name)
        if module is not None:
            engine_config = dict(module.get("engine_config") or {})
            engine_config.setdefault("run_mode", "paddle_fp16")
            module["engine_config"] = engine_config


def _use_device_argmax(pipeline) -> bool:
    """Take the recognition argmax on the GPU instead of on the CPU.

    The recognition model returns a probability for each of ~18,700 characters at every
    time step. PaddleX copies all of it to the CPU (3 GB for 300 lines) only to find the
    largest one. Here the output stays on the GPU and just the winning index and its score
    are copied, which gives the same text and scores.
    """
    import paddle

    try:
        rec = pipeline._pipeline.text_rec_model
        runner, decode = rec.runner, rec.post_op.decode
        predictor, place = runner.predictor, paddle.CUDAPlace(runner._config["device_id"] or 0)
    except (AttributeError, KeyError):
        log.warning("PaddleX internals changed; recognition argmax stays on the CPU")
        return False

    def infer(x):
        probs = predictor.run([paddle.to_tensor(a, place=place) for a in x])[0]
        return [paddle.argmax(probs, axis=-1).numpy(), paddle.max(probs, axis=-1).numpy()]

    def post_op(pred, return_word_box=False, **kwargs):
        # Same as CTCLabelDecode.__call__ after its argmax and max.
        indices, scores = pred
        lines = decode(indices, scores, is_remove_duplicate=True, return_word_box=return_word_box)
        if return_word_box:
            for i, line in enumerate(lines):
                line[2][0] *= kwargs["wh_ratio_list"][i] / kwargs["max_wh_ratio"]
        texts = [line[0] if len(line) <= 2 else (line[0], line[2]) for line in lines]
        return texts, [line[1] for line in lines]

    runner.infer = infer
    rec.post_op = post_op
    return True


# What Paddle, CUDA and cuDNN put in the message when the GPU, not the request, is at fault.
_GPU_ERROR = re.compile(
    r"out of memory|ResourceExhausted|\bCUDA|cuDNN|cuBLAS|libcuda|GPU.{0,40}(lost|unavailable)",
    re.IGNORECASE,
)


def _message(error: BaseException) -> str:
    """The error text without Paddle's C++ stack, whose symbols contain words like cudnn."""
    return str(error).rpartition("Error Message Summary:")[2]


def _is_gpu_error(error: BaseException) -> bool:
    return bool(_GPU_ERROR.search(_message(error)))


def _summary(error: BaseException) -> str:
    """The informative line of an error."""
    lines = [line.strip() for line in _message(error).splitlines()]
    # Headings and separators say nothing.
    lines = [line for line in lines if line.strip("-") and not line.endswith(":")]
    best = next((line for line in lines if _GPU_ERROR.search(line)), lines[-1] if lines else "")
    return f"{type(error).__name__}: {best}"[:300]


class _ManagedPipeline:
    """Pipeline that manages its memory, its lifetime and the device it runs on.

    - Memory is released after each call.
    - The models can be unloaded while idle; the next call loads them again.
    - With fallback on, a GPU failure moves the service to the CPU: the failed request is
      run again there, so the client still gets its result. The GPU is tried again after
      retry_seconds, and the wait doubles (up to 30 min) each time it fails again.

    PaddleX's app only ever calls `predict`, which is what makes swapping the real pipeline
    possible. predict and unload must run in the same thread (PaddleX's serial worker): that
    is what keeps a swap from hitting a running inference, and why there is no lock here.
    """

    MAX_RETRY_SECONDS = 1800

    def __init__(self, factory, device, release_memory, fallback=False, retry_seconds=60):
        self._factory = factory  # device -> pipeline
        self._preferred = device
        self._release_memory = release_memory
        self._fallback = fallback and device != "cpu"
        self._base_retry = self._retry_seconds = max(1, retry_seconds)
        self._retry_at = 0.0
        self._pipeline = None
        self._release = None
        self.device = device
        # Set by select-gpu.sh when the GPU failed its startup test; only a restart retries it.
        self.last_gpu_error = os.environ.get("OCR_GPU_PROBE_ERROR") or None
        self._failed_at_startup = device == "cpu" and self.last_gpu_error is not None
        self.fallback_count = int(self._failed_at_startup)
        self._ensure_loaded()  # at startup, so a bad config or a missing model fails right away

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def status(self) -> dict:
        return {
            "device": self.device,
            "fallbackActive": self._failed_at_startup or self.device != self._preferred,
            "fallbackCount": self.fallback_count,
            "lastGpuError": self.last_gpu_error,
            "modelsLoaded": self.loaded,
        }

    def _load(self, device: str) -> None:
        start = time.perf_counter()
        pipeline = self._factory(device)
        # Only this pipeline's predictors exist now: the previous ones went with unload().
        self._release = _make_releaser(_find_predictors())
        self._pipeline = pipeline
        self.device = device
        log.info("models loaded on %s in %.1f s", device, time.perf_counter() - start)

    def unload(self) -> None:
        # The releaser holds the predictors, so both references have to go.
        self._pipeline = None
        self._release = None
        _make_releaser([])()

    def _ensure_loaded(self) -> None:
        on_cpu = self._fallback and time.monotonic() < self._retry_at
        target = "cpu" if on_cpu else self._preferred
        if self.loaded and self.device == target:
            return
        if self.loaded:
            log.info("trying %s again", target)
            self.unload()
        reason = None
        try:
            self._load(target)
        except Exception as e:
            if target == "cpu" or not self._fallback:
                raise
            reason = _summary(e)
        # Outside the except block: there, the traceback would keep the failed models alive.
        if reason:
            self._fall_back(reason)

    def _fall_back(self, reason: str) -> None:
        self.last_gpu_error = reason
        self.fallback_count += 1
        self._retry_at = time.monotonic() + self._retry_seconds
        log.warning(
            "GPU FAILED, using the CPU (much slower); GPU retry in %d s: %s",
            self._retry_seconds,
            reason,
        )
        self._retry_seconds = min(self._retry_seconds * 2, self.MAX_RETRY_SECONDS)
        self.unload()
        self._load("cpu")

    def _run(self, *args, **kwargs):
        try:
            yield from self._pipeline.predict(*args, **kwargs)
        finally:
            if self._release_memory:
                self._release()

    def predict(self, *args, **kwargs):
        self._ensure_loaded()
        if not self._fallback or self.device == "cpu":
            yield from self._run(*args, **kwargs)
            return
        # Collect first: once a page has been handed out, the request cannot be run again.
        # PaddleX's app collects all pages anyway, so this takes no extra memory.
        results = reason = None
        try:
            results = list(self._run(*args, **kwargs))
        except Exception as e:
            if not _is_gpu_error(e):
                raise
            reason = _summary(e)
        if reason:
            self._fall_back(reason)
            yield from self._run(*args, **kwargs)
        else:
            self._retry_seconds = self._base_retry
            yield from results


def _calls_are_serial() -> bool:
    from paddlex.inference.serving.basic_serving import _app

    return hasattr(_app.PipelineWrapper, "_worker") and _app.SERVING_SERIAL_PIPELINE_CALLS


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

    if not _calls_are_serial():
        log.warning("no serial worker thread: no idle unload, idle memory may stay high")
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
    parser.add_argument("--device", help="gpu:N or cpu; default: from OCR_DEVICE")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8866)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[ocr-serve] %(message)s")

    config = load_pipeline_config(args.pipeline)
    requested = os.environ.get("OCR_DEVICE", "").strip().lower()
    device = args.device or _resolve_device(requested)
    precision = os.environ.get("OCR_PRECISION", "").strip().lower() or "auto"
    if precision not in ("auto", "fp16", "fp32"):
        raise SystemExit(f"OCR_PRECISION must be auto, fp16 or fp32, not {precision!r}")
    precision = "fp16" if precision == "auto" else precision
    device_argmax = _env_flag("OCR_DEVICE_ARGMAX", True)
    release_memory = _env_flag("OCR_RELEASE_MEMORY", True)
    # select-gpu.sh turns auto into gpu or cpu, and sets OCR_GPU_FALLBACK for auto.
    fallback = not args.device and (requested == "auto" or _env_flag("OCR_GPU_FALLBACK", False))
    if fallback and not _calls_are_serial():
        log.warning("no serial worker thread: the CPU fallback is off")
        fallback = False

    def factory(target: str):
        pipeline = create_pipeline(config=_config_for(config, target, precision), device=target)
        if device_argmax and target.startswith("gpu"):
            _use_device_argmax(pipeline)
        return pipeline

    log.info("pipeline config: %s, device: %s", args.pipeline, device)
    if device.startswith("gpu"):
        log.info(
            "precision: %s, recognition argmax on: %s, on GPU failure: %s",
            precision,
            "gpu" if device_argmax else "cpu",
            "fall back to the CPU" if fallback else "return an error",
        )
    pipeline = _ManagedPipeline(
        factory, device, release_memory, fallback, _env_int("OCR_GPU_RETRY_SECONDS", 60)
    )
    log.info("memory release after each request: %s", "on" if release_memory else "off")

    max_pages = _env_int("OCR_MAX_PAGES", 100)
    _apply_page_limit(config, max_pages)
    log.info("max PDF pages per request: %s", max_pages if max_pages > 0 else "unlimited")

    _patch_worker(pipeline, _env_int("OCR_IDLE_UNLOAD_SECONDS", 600))
    app = create_pipeline_app(pipeline, config)
    app.get("/status", operation_id="getStatus")(pipeline.status)
    if release_memory:
        app.add_middleware(_TrimAfterResponse, trim=_post_response_trim())
    run_server(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
