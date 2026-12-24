"""Decides whether a request may come in, before its body is read into memory."""

import hmac
import json
import uuid

PUBLIC_PATHS = ("/health", "/status")  # for monitoring; neither shows any document content
TO_DISK = "/jobs"  # uploads that do not stay in RAM; they have their own limits (jobs.py)
MAX_DISCARD = 256 << 20  # bytes of a refused body to read before answering


class _BodyTooLarge(Exception):
    pass


class Guard:
    """ASGI middleware: 401 without the API key, 413 for a large body, 429 when busy.

    Only one request is processed at a time and the others wait with their files in RAM, so
    the number of requests let in, times the body limit, is what bounds that RAM.
    """

    def __init__(self, app, api_key: str = "", max_file_mb: int = 0, max_requests: int = 0):
        self.app = app
        self._key = api_key.encode()
        self._max_file_mb = max_file_mb
        # base64 makes a file a third larger; the rest is for the other fields.
        self._max_body = (max_file_mb << 20) * 4 // 3 + 65536 if max_file_mb > 0 else 0
        self._max_requests = max_requests
        self.active = self.rejected = 0

    def status(self) -> dict:
        return {"active": self.active, "max": self._max_requests, "rejected": self.rejected}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        if self._key and not self._authorized(headers.get(b"authorization", b"")):
            await _refuse(receive, send, 401, "Missing or wrong API key", (b"www-authenticate", b"Bearer"))
            return
        if scope["method"] != "POST" or scope["path"] == TO_DISK:
            await self.app(scope, receive, send)
            return
        too_large = f"File is larger than {self._max_file_mb} MB (OCR_MAX_FILE_MB)"
        length = headers.get(b"content-length", b"")
        if self._max_body and length.isdigit() and int(length) > self._max_body:
            await _refuse(receive, send, 413, too_large)
            return
        if 0 < self._max_requests <= self.active:
            self.rejected += 1
            await _refuse(receive, send, 429, "Too many requests in progress", (b"retry-after", b"10"))
            return

        received, started, overflow, more = 0, False, False, True

        async def limited_receive():
            nonlocal received, overflow, more
            message = await receive()
            received += len(message.get("body", b""))
            more = message.get("more_body", False)
            if self._max_body and received > self._max_body:  # sent without a length
                overflow = True
                raise _BodyTooLarge
            return message

        async def watched_send(message):
            nonlocal started
            if overflow and not started:
                return  # the app turned _BodyTooLarge into its own error; ours is sent below
            started = True
            await send(message)

        self.active += 1
        try:
            await self.app(scope, limited_receive, watched_send)
        except _BodyTooLarge:
            pass
        finally:
            self.active -= 1
        if overflow and not started:
            # Nothing is left to read after the last part: receive would wait for a disconnect.
            await (_refuse(receive, send, 413, too_large) if more else _reply(send, 413, too_large))

    def _authorized(self, header: bytes) -> bool:
        scheme, _, key = header.partition(b" ")
        return scheme.lower() == b"bearer" and hmac.compare_digest(key.strip(), self._key)


async def _refuse(receive, send, status: int, message: str, *headers) -> None:
    """Answer after reading the rest of the body, without keeping it.

    Most clients read the answer only after sending everything. If the connection were closed
    before that, they would report a broken connection and never see the status.
    """
    discarded = 0
    while discarded < MAX_DISCARD:
        message_in = await receive()
        if message_in["type"] != "http.request":
            return  # the client has gone
        discarded += len(message_in.get("body", b""))
        if not message_in.get("more_body"):
            break
    await _reply(send, status, message, *headers)


async def _reply(send, status: int, message: str, *headers) -> None:
    """An error in the same shape as PaddleX's."""
    body = {"logId": str(uuid.uuid4()), "errorCode": status, "errorMsg": message}
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [(b"content-type", b"application/json"), *headers],
    })
    await send({"type": "http.response.body", "body": json.dumps(body).encode()})
