"""Request codes in the log and the answers, quiet health checks, and /health
telling the truth about the databases."""
import asyncio
import logging

import httpx

from app.core import logs, metrics
from app.main import app


def client(**kw):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app, raise_app_exceptions=False), base_url="http://t", **kw)


async def _ok():
    return None


async def _down():
    raise OSError("no route")


async def test_health_says_which_database_is_down(monkeypatch):
    monkeypatch.setattr(metrics, "_ping_database", _ok)
    monkeypatch.setattr(metrics, "_read_chroma", _ok)
    async with client() as c:
        r = await c.get("/health")
        assert (r.status_code, r.json()) == (200, {"status": "healthy"})
        monkeypatch.setattr(metrics, "_ping_database", _down)
        r = await c.get("/health")
        assert (r.status_code, r.json()["down"]) == (503, ["database"])


async def test_a_database_that_hangs_counts_as_down(monkeypatch):
    async def hangs():
        await asyncio.sleep(60)

    real = asyncio.wait_for
    monkeypatch.setattr(metrics.asyncio, "wait_for", lambda aw, timeout: real(aw, 0.05))
    monkeypatch.setattr(metrics, "_ping_database", _ok)
    monkeypatch.setattr(metrics, "_read_chroma", hangs)
    assert await metrics.dependencies_down() == ["chromadb"]


async def test_each_request_is_one_line_with_its_code_and_without_the_query(monkeypatch, caplog):
    monkeypatch.setattr(metrics, "_ping_database", _ok)
    monkeypatch.setattr(metrics, "_read_chroma", _ok)
    caplog.handler.addFilter(logs._AddRequestId())
    with caplog.at_level(logging.INFO, logger="access"):
        async with client() as c:
            await c.get("/health")  # every few seconds: not logged
            r = await c.get("/nowhere?q=private")
    lines = [x for x in caplog.records if x.name == "access"]
    assert len(lines) == 1 and lines[0].getMessage().startswith("GET /nowhere 404 ")
    assert "private" not in lines[0].getMessage()
    assert r.headers["x-request-id"] == lines[0].request_id != "-"


async def test_an_unexpected_error_shows_the_code_that_is_in_the_log(monkeypatch, caplog):
    async def boom():
        raise RuntimeError("bug")

    monkeypatch.setattr(metrics, "dependencies_down", boom)
    caplog.handler.addFilter(logs._AddRequestId())
    async with client() as c:
        r = await c.get("/health")
    error = next(x for x in caplog.records if x.levelno == logging.ERROR)
    assert r.status_code == 500 and "bug" not in r.text
    assert error.request_id in r.json()["detail"] and r.headers["x-request-id"] == error.request_id
