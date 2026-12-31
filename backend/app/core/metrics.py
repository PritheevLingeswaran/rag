"""Numbers for monitoring, served as ``/metrics`` in the Prometheus format.

The route sits outside ``/api``, so the web server never forwards it: only
containers on the internal network (and this computer) can read it.
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import time
from pathlib import Path

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from sqlalchemy import text

from app.core.config import settings
from app.core.logs import PROBES

logger = logging.getLogger(__name__)
router = APIRouter(include_in_schema=False)

REQUESTS = Counter("smartrag_http_requests_total", "Finished HTTP requests", ["method", "route", "status"])
SECONDS = Histogram("smartrag_http_request_seconds", "Time until the last byte of the answer", ["route"],
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300))
# A chat that fails halfway still answers 200, and AI provider failures are
# caught where they happen: the error log is the one place that sees them all.
LOG_ERRORS = Counter("smartrag_log_errors_total", "Error lines in the log", ["logger"])

UP = Gauge("smartrag_dependency_up", "1 if the service answers", ["name"])
DOCUMENTS = Gauge("smartrag_documents", "Documents by status", ["status"])
JOBS = Gauge("smartrag_ingestion_jobs", "Active ingestion jobs", ["status"])
TOKENS = Gauge("smartrag_llm_tokens", "Tokens in the usage records", ["model", "direction"])
COST = Gauge("smartrag_llm_cost_usd", "Estimated cost in the usage records", ["model"])
DISK_FREE = Gauge("smartrag_disk_free_ratio", "Free share of the data disk")
BACKUP_AT = Gauge("smartrag_backup_last_success_timestamp", "When the last backup finished (0 = never)")


class ErrorCounter(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.ERROR)

    def emit(self, record: logging.LogRecord) -> None:
        LOG_ERRORS.labels(record.name).inc()


class MetricsMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started, status = time.monotonic(), 500

        async def _send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, _send)
        finally:
            # The template ("/chat/{id}"), not the address: ids would make a series each.
            route = getattr(scope.get("route"), "path", None) or "other"
            if route not in PROBES:
                REQUESTS.labels(scope["method"], route, str(status)).inc()
                SECONDS.labels(route).observe(time.monotonic() - started)


async def _read_database() -> None:
    from app.core.database import engine
    async with engine.connect() as conn:
        for gauge, sql in (
            (DOCUMENTS, "SELECT status::text, count(*) FROM documents GROUP BY 1"),
            # "stuck": the worker that ran it is gone; the next worker takes it over
            (JOBS, "SELECT CASE WHEN status = 'running' AND coalesce(heartbeat_at, started_at) "
                   "< now() AT TIME ZONE 'utc' - interval '2 minutes' THEN 'stuck' ELSE status END, count(*) "
                   "FROM ingestion_jobs WHERE status IN ('queued', 'running') GROUP BY 1"),
        ):
            gauge.clear()
            for status, n in await conn.execute(text(sql)):
                gauge.labels(status).set(n)
        TOKENS.clear()
        COST.clear()
        for model, tin, tout, cost in await conn.execute(text(
                "SELECT coalesce(model, '?'), sum(input_tokens + cache_read_tokens + cache_write_tokens), "
                "sum(output_tokens), sum(cost_usd) FROM usage_records GROUP BY 1")):
            TOKENS.labels(model, "in").set(tin)
            TOKENS.labels(model, "out").set(tout)
            COST.labels(model).set(cost)


async def _read_chroma() -> None:
    import httpx
    async with httpx.AsyncClient(timeout=5) as client:
        r = await client.get(f"http://{settings.CHROMA_HOST}:{settings.CHROMA_PORT}/api/v2/heartbeat")
        r.raise_for_status()


def _chroma_check() -> dict:
    return {} if settings.NEXUSRAG_VECTOR_STORE == "postgres" else {"chromadb": _read_chroma}


async def _ping_database() -> None:
    from app.core.database import engine
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))


async def dependencies_down() -> list[str]:
    """Names of the databases that do not answer within three seconds."""
    checks = {"database": _ping_database, **_chroma_check()}
    results = await asyncio.gather(*(asyncio.wait_for(check(), 3) for check in checks.values()),
                                   return_exceptions=True)
    return [name for name, result in zip(checks, results) if isinstance(result, Exception)]


@router.get("/metrics")
async def metrics() -> Response:
    for name, check in {"database": _read_database, **_chroma_check()}.items():
        try:
            await check()
            UP.labels(name).set(1)
        except Exception as e:  # noqa: BLE001 - "down" is the answer, not a failure of this page
            logger.warning("%s does not answer: %r", name, e)
            UP.labels(name).set(0)
    disk = shutil.disk_usage(settings.BASE_DIR)
    DISK_FREE.set(disk.free / disk.total)
    try:
        BACKUP_AT.set(float(Path(settings.NEXUSRAG_BACKUP_STATUS_FILE).read_text()))
    except (OSError, ValueError):
        BACKUP_AT.set(0)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def install(app) -> None:
    logging.getLogger().addHandler(ErrorCounter())
    app.add_middleware(MetricsMiddleware)
    if not settings.NEXUSRAG_WEB_DIR:  # else no web server keeps /metrics off the internet
        app.include_router(router)
