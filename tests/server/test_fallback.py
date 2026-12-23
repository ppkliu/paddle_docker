"""_ManagedPipeline 的 GPU → CPU 降級測試，用假的 pipeline，不需要 GPU 或模型。

在 image 裡執行（serve.py 需要 PaddleX）：
  docker run --rm -e OCR_DEVICE=cpu -v "$PWD:/repo:ro" paddleocr:latest \\
      python3 -B -m unittest discover -s /repo/tests/server
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import serve  # noqa: E402

# Paddle 的錯誤格式：C++ 堆疊在前，函式名稱本身就含有 cudnn、GPU 等字樣
STACK = "C++ Traceback:\n0   phi::ConvCudnnKernel<phi::GPUContext>\n---\nError Message Summary:\n---\n"
OOM = MemoryError(STACK + "ResourceExhaustedError: \nOut of memory error on GPU 0.")


class Fakes:
    """記錄載入過的裝置；gpu_errors 是接下來 GPU 推論要丟出的錯誤。"""

    def __init__(self):
        self.loads, self.gpu_errors, self.gpu_load_error = [], [], None

    def __call__(self, device):
        self.loads.append(device)
        if device != "cpu" and self.gpu_load_error:
            raise self.gpu_load_error
        fakes = self

        class Pipeline:
            def predict(self, pages):
                for page in pages:
                    if page == "b" and device != "cpu" and fakes.gpu_errors:
                        raise fakes.gpu_errors.pop(0)
                    yield f"{device}:{page}"

        return Pipeline()


class FallbackTest(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        for target, value in (
            ("serve.time.monotonic", lambda: self.now),
            ("serve._make_releaser", lambda predictors: lambda: None),
            ("serve._find_predictors", list),
        ):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        serve.log.disabled = True
        self.fakes = Fakes()

    def make(self, device="gpu:0", fallback=True):
        return serve._ManagedPipeline(self.fakes, device, True, fallback, 60)

    def run_pages(self, pipeline):
        with pipeline.session():
            return [pipeline.predict(page) for page in ("a", "b")]

    def test_healthy_gpu_is_used(self):
        self.assertEqual(self.run_pages(self.make()), ["gpu:0:a", "gpu:0:b"])

    def test_request_goes_on_from_the_failed_page_on_cpu(self):
        p = self.make()
        self.fakes.gpu_errors = [OOM]  # 第 2 頁才失敗，第 1 頁的結果保留
        self.assertEqual(self.run_pages(p), ["gpu:0:a", "cpu:b"])
        self.assertTrue(p.status()["fallbackActive"])
        self.assertEqual(
            p.status()["lastGpuError"], "MemoryError: Out of memory error on GPU 0."
        )

    def test_returns_to_gpu_after_the_wait(self):
        p = self.make()
        self.fakes.gpu_errors = [OOM]
        self.run_pages(p)
        self.now += 59
        self.assertEqual(self.run_pages(p)[0], "cpu:a")
        self.now += 2
        self.assertEqual(self.run_pages(p)[0], "gpu:0:a")
        self.assertFalse(p.status()["fallbackActive"])

    def test_wait_doubles_while_the_gpu_keeps_failing_then_resets(self):
        p = self.make()
        self.fakes.gpu_errors = [OOM, OOM]
        self.run_pages(p)
        self.now += 61
        self.assertEqual(self.run_pages(p)[1], "cpu:b")
        self.now += 61  # 第二次要等 120 秒
        self.assertEqual(self.run_pages(p)[0], "cpu:a")
        self.now += 60
        self.assertEqual(self.run_pages(p)[0], "gpu:0:a")
        self.assertEqual(p._retry_seconds, 60)

    def test_load_failure_falls_back(self):
        self.fakes.gpu_load_error = OSError("(External) CUDA error(100), no CUDA-capable device")
        p = self.make()
        self.assertEqual(self.fakes.loads, ["gpu:0", "cpu"])
        self.assertEqual(self.run_pages(p)[0], "cpu:a")

    def test_idle_unload_keeps_the_fallback(self):
        p = self.make()
        self.fakes.gpu_errors = [OOM]
        self.run_pages(p)
        p.unload()
        self.assertEqual(self.run_pages(p)[0], "cpu:a")
        p.unload()
        self.now += 61
        self.assertEqual(self.run_pages(p)[0], "gpu:0:a")

    def test_request_errors_do_not_trigger_the_fallback(self):
        p = self.make()
        self.fakes.gpu_errors = [ValueError(STACK + "InvalidArgumentError: bad input shape")]
        with self.assertRaises(ValueError):
            self.run_pages(p)
        self.assertEqual(p.device, "gpu:0")

    def test_startup_probe_failure_is_reported(self):
        with mock.patch.dict("os.environ", OCR_GPU_PROBE_ERROR="CUDA error(803)"):
            status = self.make(device="cpu", fallback=False).status()
        self.assertTrue(status["fallbackActive"])
        self.assertEqual(status["lastGpuError"], "CUDA error(803)")

    def test_without_fallback_the_error_is_raised(self):
        p = self.make(fallback=False)
        self.fakes.gpu_errors = [OOM]
        with self.assertRaises(MemoryError):
            self.run_pages(p)
        self.assertEqual(p.device, "gpu:0")

    def test_optional_work_does_not_move_the_service_to_cpu(self):
        p = self.make()
        self.fakes.gpu_errors = [OOM, ValueError("bad input")]
        with p.session():
            p.predict("a")
            self.assertIsNone(p.try_predict("b"))
            with self.assertRaises(ValueError):
                p.try_predict("b")
        self.assertEqual((p.device, p.fallback_count), ("gpu:0", 0))

    def test_session_without_ocr_does_not_load_models(self):
        p = self.make()
        p.unload()
        with p.session():
            pass
        self.assertFalse(p.loaded)


if __name__ == "__main__":
    unittest.main()
