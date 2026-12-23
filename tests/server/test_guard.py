"""存取控制與通知的測試。執行方式見 test_fallback.py。"""

import asyncio
import http.server
import json
import logging
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from alerts import Alerts  # noqa: E402
from guard import Guard  # noqa: E402


class GuardTest(unittest.IsolatedAsyncioTestCase):
    async def app(self, scope, receive, send):
        """讀完整個 body 再回 200；hold 尚未設定時會等著。"""
        self.reached += 1
        while (await receive()).get("more_body"):
            pass
        await self.hold.wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def asyncSetUp(self):
        self.reached, self.hold = 0, asyncio.Event()
        self.hold.set()

    async def request(self, guard, *chunks, path="/ocr", method="POST", **headers):
        sent, body, finished = [], list(chunks), []

        async def receive():
            self.assertFalse(finished, "已經讀完，再讀會卡住")
            finished.append(True) if len(body) <= 1 else None
            chunk = body.pop(0) if body else b""
            return {"type": "http.request", "body": chunk, "more_body": bool(body)}

        async def send(message):
            sent.append(message)

        raw = [(k.replace("_", "-").encode(), v.encode()) for k, v in headers.items()]
        scope = {"type": "http", "path": path, "method": method, "headers": raw}
        await guard(scope, receive, send)
        self.assertEqual(body, [])  # 沒讀完就回應，客戶端會看到連線中斷而不是狀態碼
        starts = [m for m in sent if m["type"] == "http.response.start"]
        self.assertEqual(len(starts), 1)
        return starts[0]["status"], dict(starts[0]["headers"]), sent[-1]["body"]

    async def test_api_key(self):
        guard = Guard(self.app, api_key="secret")
        for headers in ({}, {"authorization": "Bearer wrong"}, {"authorization": "secret"}):
            status, _, body = await self.request(guard, **headers)
            self.assertEqual((status, json.loads(body)["errorCode"]), (401, 401))
        self.assertEqual(self.reached, 0)
        self.assertEqual((await self.request(guard, authorization="Bearer secret"))[0], 200)
        self.assertEqual((await self.request(guard, path="/docs", method="GET"))[0], 401)
        for path in ("/health", "/status"):
            self.assertEqual((await self.request(guard, path=path, method="GET"))[0], 200)

    async def test_large_body(self):
        guard = Guard(self.app, max_file_mb=1)
        self.assertEqual((await self.request(guard, content_length="1400000"))[0], 200)
        self.assertEqual((await self.request(guard, content_length="1500000"))[0], 413)
        self.assertEqual(self.reached, 1)
        chunks = [b"x" * 500_000] * 3  # 沒有宣告長度
        self.assertEqual((await self.request(guard, *chunks))[0], 413)
        self.assertEqual(guard.active, 0)

        async def app_that_answers_errors(scope, receive, send):  # 和 FastAPI 一樣
            try:
                await self.app(scope, receive, send)
            except Exception:
                await send({"type": "http.response.start", "status": 400, "headers": []})
                await send({"type": "http.response.body", "body": b""})

        guard = Guard(app_that_answers_errors, max_file_mb=1)
        self.assertEqual((await self.request(guard, *chunks))[0], 413)

    async def test_busy(self):
        guard = Guard(self.app, max_requests=2)
        self.hold.clear()
        waiting = [asyncio.create_task(self.request(guard)) for _ in range(2)]
        await asyncio.sleep(0)
        status, headers, _ = await self.request(guard, b"x", b"y")
        self.assertEqual((status, headers[b"retry-after"]), (429, b"10"))
        self.assertEqual(guard.status(), {"active": 2, "max": 2, "rejected": 1})
        self.hold.set()
        self.assertEqual([r[0] for r in await asyncio.gather(*waiting)], [200, 200])
        self.assertEqual((await self.request(guard))[0], 200)


class AlertsTest(unittest.TestCase):
    def test_posts_json_and_survives_a_dead_webhook(self):
        received, arrived = [], threading.Event()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.end_headers()
                arrived.set()

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        Alerts(f"http://127.0.0.1:{server.server_port}/hook").send("gpu_failed", "x", reason="OOM")
        self.assertTrue(arrived.wait(5))
        self.assertEqual((received[0]["event"], received[0]["reason"]), ("gpu_failed", "OOM"))
        logging.getLogger("ocr-serve").disabled = False  # 其他測試會關掉它
        with self.assertLogs("ocr-serve", "WARNING") as logs:
            Alerts("http://127.0.0.1:1/secret-token", timeout=1)._post({"event": "x"})
        self.assertNotIn("secret-token", logs.output[0])


if __name__ == "__main__":
    unittest.main()
