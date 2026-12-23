"""Tells an operator that the service moved to the CPU, or back to the GPU."""

import json
import logging
import platform
import threading
import urllib.request

log = logging.getLogger("ocr-serve")


class Alerts:
    """POSTs JSON to a webhook. `text` is the field Slack and Mattermost show.

    Runs in its own thread: a slow or dead webhook must not delay a request.
    """

    def __init__(self, url: str = "", timeout: float = 10):
        self._url = url
        self._timeout = timeout

    def send(self, event: str, text: str, **details) -> None:
        if self._url:
            body = {"event": event, "text": text, "host": platform.node(), **details}
            threading.Thread(target=self._post, args=(body,), daemon=True).start()

    def _post(self, body: dict) -> None:
        request = urllib.request.Request(
            self._url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            urllib.request.urlopen(request, timeout=self._timeout).close()
        except Exception as e:
            # The URL often holds a secret, so it is not logged.
            log.warning("alert %s was not delivered: %s", body["event"], type(e).__name__)
