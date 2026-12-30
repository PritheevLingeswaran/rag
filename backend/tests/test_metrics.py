"""/metrics: requests by route template, error lines, and services that are down."""
import logging

import httpx
from fastapi import FastAPI
from prometheus_client import REGISTRY

from app.core import metrics


def value(metric, **labels):
    return REGISTRY.get_sample_value(metric, labels) or 0


async def test_requests_are_counted_by_route_template_and_metrics_survive_a_dead_database(monkeypatch):
    async def down():
        raise OSError("no route")

    monkeypatch.setattr(metrics, "_read_database", down)
    monkeypatch.setattr(metrics, "_read_chroma", down)
    app = FastAPI()
    metrics.install(app)

    @app.get("/thing/{n}")
    async def thing(n: int):
        return n

    unknown = {"method": "GET", "route": "other", "status": "404"}
    before = value("smartrag_http_requests_total", **unknown)  # other tests ask for unknown pages too
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as c:
        await c.get("/thing/1")
        await c.get("/thing/2")
        await c.get("/nowhere/secret-id")
        body = await c.get("/metrics")
    assert value("smartrag_http_requests_total", method="GET", route="/thing/{n}", status="200") == 2
    assert value("smartrag_http_requests_total", **unknown) == before + 1
    assert body.status_code == 200 and "secret-id" not in body.text
    assert value("smartrag_dependency_up", name="database") == 0


def test_error_lines_are_counted():
    handler = metrics.ErrorCounter()
    log = logging.getLogger("test.metrics")
    log.propagate = False  # the app may have put the same handler on the root logger
    log.addHandler(handler)
    try:
        log.warning("fine")
        log.error("broken")
    finally:
        log.removeHandler(handler)
    assert value("smartrag_log_errors_total", logger="test.metrics") == 1
