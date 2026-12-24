"""非同步工作的測試：用有文字層的 PDF，不需要 GPU 或模型。執行方式見 test_fallback.py。"""

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobs  # noqa: E402
import ocr_api  # noqa: E402
from test_pages import SENTENCE, make_pdf, text_at  # noqa: E402


class Upload:
    """像 Starlette 的 Request，一次送來一小段。"""

    def __init__(self, data: bytes, length=None, **query):
        self.query_params, self._data, self.read = query, data, 0
        self.consumed = False
        self.headers = {} if length is None else {"content-length": str(length)}

    async def stream(self):
        if self.consumed:
            raise RuntimeError("Stream consumed")
        while self.read < len(self._data):
            part = self._data[self.read : self.read + 700]
            self.read += len(part)
            yield part
        self.consumed = True


class Pipeline:
    def __init__(self):
        self.turns = []

    def run(self, page, count):
        self.turns.append(count)
        return [page(i) for i in range(count)]


class JobsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = jobs.JobSettings(dir=folder.name, max_file_mb=1)
        self.pipeline = Pipeline()

    def start(self) -> jobs.Jobs:
        async def call(func, *args):
            return await asyncio.to_thread(func, *args)

        queue = jobs.Jobs(
            self.settings,
            lambda request: ocr_api.make_task(request, ocr_api.Settings(), layout=False),
            lambda task: self.pipeline,
            call,
        )
        queue.load()
        return queue

    def pdf(self, pages=6):
        return make_pdf(text_at(100, 742, SENTENCE), pages=pages)

    async def finish(self, queue, *waiting):
        worker = asyncio.create_task(queue.work())
        try:
            async with asyncio.timeout(20):
                while not all(job.ended for job in waiting):
                    await asyncio.sleep(0.01)
        finally:
            worker.cancel()

    async def refused(self, status, upload):
        with self.assertRaises(HTTPException) as caught:
            await self.start().create(upload)
        self.assertEqual(caught.exception.status_code, status)
        self.assertEqual(upload.read, len(upload._data))  # 讀完才回答，客戶端才看得到原因
        self.assertEqual(list(Path(self.settings.dir).iterdir()), [])

    async def test_pages_come_back_in_order_and_in_parts(self):
        queue = self.start()
        job = await queue.create(Upload(self.pdf(), pages="1-3,5-"))
        self.assertEqual((job.view().pages, job.view().totalPages), (5, 6))
        empty = job.result(1, 50)
        self.assertEqual((empty.status, empty.ocrResults, empty.next), ("queued", [], 1))
        await self.finish(queue, job)
        self.assertEqual(self.pipeline.turns, [4, 1])  # 分次處理，別的請求可以插進來
        first = job.result(1, 3)
        self.assertEqual(([p.page for p in first.ocrResults], first.next), ([1, 2, 3], 5))
        last = job.result(first.next, 3)
        self.assertEqual(([p.page for p in last.ocrResults], last.next), ([5, 6], None))
        self.assertEqual(last.ocrResults[0].prunedResult["rec_texts"], [SENTENCE])
        self.assertFalse(job.input.exists())  # 原檔在結束時刪除

    async def test_jobs_take_turns(self):
        queue = self.start()
        large = await queue.create(Upload(self.pdf(12)))
        small = await queue.create(Upload(self.pdf(1)))
        await self.finish(queue, large, small)
        self.assertEqual(self.pipeline.turns, [4, 1, 4, 4])
        self.assertLess(small.finished, large.finished)

    async def test_a_restart_goes_on_from_the_finished_pages(self):
        queue = self.start()
        job = await queue.create(Upload(self.pdf()))
        await queue._turn(job)
        (Path(self.settings.dir) / ("0" * 32)).mkdir()  # 傳到一半的檔案
        queue = self.start()
        again = queue.get(job.id)
        self.assertEqual((again.view().pagesDone, again.status), (4, "running"))
        self.assertEqual(len(list(Path(self.settings.dir).iterdir())), 1)
        await self.finish(queue, again)
        self.assertEqual((self.pipeline.turns, again.status), ([4, 2], "done"))

    async def test_only_the_bad_page_is_given_up(self):
        process = ocr_api.process_page

        def broken(pipeline, source, index, task):
            if source.page_number(index) == 3:
                raise HTTPException(422, "Page 3 cannot be read")
            return process(pipeline, source, index, task)

        queue = self.start()
        job = await queue.create(Upload(self.pdf()))
        with mock.patch.object(ocr_api, "process_page", broken):
            await self.finish(queue, job)
        self.assertEqual((job.status, job.failed), ("done", {3: "Page 3 cannot be read"}))
        self.assertEqual([p.page for p in job.result(1, 50).ocrResults], [1, 2, 4, 5, 6])

    async def test_a_page_that_kills_the_service_is_given_up(self):
        job = await self.start().create(Upload(self.pdf(2)))
        for _ in range(jobs.MAX_ATTEMPTS):  # 每次都在處理第 1 頁時中止

            async def killed(*args):
                raise KeyboardInterrupt

            queue = self.start()
            queue._call = killed
            with self.assertRaises(KeyboardInterrupt):
                await queue._turn(queue.get(job.id))
        queue = self.start()
        job = queue.get(job.id)
        await self.finish(queue, job)
        self.assertEqual((job.status, list(job.failed), sorted(job.done)), ("done", [1], [2]))

    async def test_delete(self):
        queue = self.start()
        waiting, busy = [await queue.create(Upload(self.pdf())) for _ in range(2)]
        queue.delete(waiting)
        self.assertFalse(waiting.folder.exists())
        call = queue._call

        async def deleted_meanwhile(*args):
            queue.delete(busy)
            self.assertTrue(busy.folder.exists())  # 還在用
            return await call(*args)

        queue._call = deleted_meanwhile
        worker = asyncio.create_task(queue.work())
        async with asyncio.timeout(20):
            while busy.folder.exists():
                await asyncio.sleep(0.01)
        worker.cancel()
        self.assertEqual(busy.done, set())
        with self.assertRaises(HTTPException):
            queue.get(busy.id)

    async def test_old_results_are_removed(self):
        queue = self.start()
        job = await queue.create(Upload(self.pdf(1)))
        await self.finish(queue, job)
        queue._remove_old()
        self.assertTrue(job.folder.exists())
        job.finished -= 25 * 3600
        queue._remove_old()
        self.assertFalse(job.folder.exists())

    async def test_refused_uploads_leave_nothing_behind(self):
        await self.refused(422, Upload(b"not a pdf or an image"))
        await self.refused(422, Upload(b""))
        await self.refused(422, Upload(self.pdf(), pages="9"))
        await self.refused(422, Upload(self.pdf(), layuot="true"))
        await self.refused(422, Upload(self.pdf(), mergeLines="maybe"))
        await self.refused(422, Upload(self.pdf(), layout="true"))  # 這台沒有開
        await self.refused(413, Upload(b"%PDF-" + b"x" * (1 << 20)))
        await self.refused(413, Upload(self.pdf(), length=2 << 20))
        self.settings.max_pages = 5
        await self.refused(422, Upload(self.pdf()))
        self.settings.max_waiting = 0
        await self.refused(429, Upload(self.pdf()))

    async def test_options_are_stored_with_their_types(self):
        queue = self.start()
        job = await queue.create(Upload(self.pdf(1), fileType="0", mergeLines="true"))
        saved = json.loads((job.folder / "job.json").read_text())
        self.assertEqual(saved["options"], {"fileType": 0, "mergeLines": True})


if __name__ == "__main__":
    unittest.main()
