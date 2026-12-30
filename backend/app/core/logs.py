"""Log lines with the time, and a code that ties together the lines of one
request (the ``X-Request-ID`` response header) or of one ingestion job."""
from __future__ import annotations

import logging
import secrets
import time
from contextvars import ContextVar

request_id: ContextVar[str] = ContextVar("request_id", default="-")
access = logging.getLogger("access")

# Asked every few seconds by Docker and Prometheus
PROBES = ("/health", "/ready", "/metrics")
# Libraries that report every call they make
NOISY = ("httpx", "httpx2", "google_genai.models", "lightrag", "nano-vectordb", "sentence_transformers.base.model")


class _AddRequestId(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


def setup() -> None:
    handler = logging.StreamHandler()
    handler.addFilter(_AddRequestId())
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    for name in NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)
    # Uvicorn brings its own format; RequestLogMiddleware replaces its access log
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True
    logging.getLogger("uvicorn.access").disabled = True


class RequestLogMiddleware:
    """One line per finished request. The query string is left out: it can hold
    what a user searched for."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        # Not reset afterwards: the handler for unexpected errors runs outside
        # this middleware and logs with the same code.
        request_id.set(code := secrets.token_hex(4))
        started, status = time.monotonic(), 500

        async def _send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*(message.get("headers") or []), (b"x-request-id", code.encode())]}
            await send(message)

        try:
            await self.app(scope, receive, _send)
        finally:
            if scope["path"] not in PROBES or status >= 500:
                access.info("%s %s %s %.2fs", scope["method"], scope["path"], status, time.monotonic() - started)
