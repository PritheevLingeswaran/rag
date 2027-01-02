"""The light version (vectors in Postgres, no local models) and the public demo."""
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import func, select

from app.core.config import Settings, settings
from app.models import ChatMessage, Document, KnowledgeBase
from app.models.auth import AuditLog, User
from app.models.document import DocumentStatus
from app.services import demo, lexical_search
from test_multi_user import env  # noqa: F401  (fixture)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("given,used", [
    ("postgresql://u:p%40s@ep-a-1-pooler.eu.aws.neon.tech/db?sslmode=require&channel_binding=require",
     "postgresql+asyncpg://u:p%40s@ep-a-1.eu.aws.neon.tech/db?ssl=require"),
    ("postgres://u:p@host:5432/db", "postgresql+asyncpg://u:p@host:5432/db"),
    ("postgresql+asyncpg://u:p@localhost:5433/db", "postgresql+asyncpg://u:p@localhost:5433/db"),
])
def test_a_database_address_works_as_the_host_shows_it(given, used):
    assert Settings(DATABASE_URL=given, _env_file=None).DATABASE_URL == used


# ---------------------------------------------------------------------------
# Vectors in Postgres
# ---------------------------------------------------------------------------

@pytest.fixture
async def store(pg_sessionmaker, monkeypatch):
    import asyncio

    pytest.importorskip("psycopg")
    from app.services import pg_vector_store as pg

    url = pg_sessionmaker.kw["bind"].url.render_as_string(hide_password=False)
    monkeypatch.setattr(settings, "DATABASE_URL", url)
    pg._engine.cache_clear()
    async with pg_sessionmaker() as db:
        kb, other = KnowledgeBase(name="a"), KnowledgeBase(name="b")
        db.add_all([kb, other])
        await db.flush()
        docs = [Document(workspace_id=w.id, filename=f"{i}", original_filename=f"{i}.md", file_type="md", file_size=1,
                         status=DocumentStatus.INDEXED) for i, w in enumerate((kb, kb, other))]
        db.add_all(docs)
        await db.commit()
        vectors = {docs[0].id: [1.0, 0.0], docs[1].id: [3.0, 3.0], docs[2].id: [1.0, 0.0]}
        for d in docs:
            meta = {"document_id": d.id, "chunk_index": 0, "year": 2024 if d is docs[0] else 2023}
            row = {"id": f"doc_{d.id}_chunk_0", "document_id": d.id, "chunk_index": 0, "content": f"text {d.id}",
                   "metadata": meta}
            await lexical_search.upsert_chunks(db, d.workspace_id, [row])
            await db.commit()
            await asyncio.to_thread(pg.PostgresVectorStore(d.workspace_id).add_documents,
                                    [row["id"]], [vectors[d.id]], [row["content"]], [meta])
        yield NS(vs=pg.PostgresVectorStore(kb.id), docs=[d.id for d in docs], db=db, thread=asyncio.to_thread)
    engine = pg._engine()
    with engine.begin() as c:
        pg.VECTORS.drop(c)
    engine.dispose()
    pg._engine.cache_clear()


async def test_postgres_vectors_find_filter_and_forget(store):
    a, b, _ = store.docs
    found = await store.thread(store.vs.query, [1.0, 0.1], 5)
    assert found["ids"] == [f"doc_{a}_chunk_0", f"doc_{b}_chunk_0"]  # nearest first, only this workspace
    assert found["documents"][0] == f"text {a}" and found["metadatas"][0]["year"] == 2024
    assert found["distances"][0] < 0.01 < found["distances"][1]
    only = await store.thread(store.vs.query, [1.0, 0.1], 5, {"$and": [{"document_id": {"$in": [a, b]}}, {"year": 2023}]})
    assert only["ids"] == [f"doc_{b}_chunk_0"]
    assert (await store.thread(store.vs.get_by_ids, [f"doc_{b}_chunk_0"]))["documents"] == [f"text {b}"]

    from app.services.vector_store import EmbeddingModelChanged
    await store.thread(store.vs.check_dimension, 2)
    with pytest.raises(EmbeddingModelChanged):
        await store.thread(store.vs.check_dimension, 3)

    await store.db.delete(await store.db.get(Document, a))  # the vector goes with the document
    await store.db.commit()
    assert await store.thread(store.vs.count) == 1
    await store.thread(store.vs.delete_by_document_id, b)
    assert await store.thread(store.vs.count) == 0


def test_google_vectors_say_what_is_a_question(monkeypatch):
    from app.services.embedder import GeminiEmbeddingService
    calls = []

    def embed_content(model, contents, config):
        calls.append((config.task_type, len(contents), config.output_dimensionality))
        return NS(embeddings=[NS(values=[0.0]) for _ in contents])

    svc = GeminiEmbeddingService("gemini-embedding-001")
    svc._model = NS(models=NS(embed_content=embed_content))
    assert len(svc.embed_texts(["x"] * 60)) == 60
    svc.embed_query("q")
    svc.embed_queries(["q", "r"])
    assert calls == [("RETRIEVAL_DOCUMENT", 50, 768), ("RETRIEVAL_DOCUMENT", 10, 768),
                     ("RETRIEVAL_QUERY", 1, 768), ("RETRIEVAL_QUERY", 2, 768)]


def test_light_parser_reads_a_pdf_page_by_page(tmp_path, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    from app.services.document_parser.light_parser import LightDocumentParser

    def reader(texts):
        return lambda path: NS(pages=[NS(extract_text=lambda t=t: t) for t in texts])

    parser = LightDocumentParser(1, tmp_path)
    monkeypatch.setattr(pypdf, "PdfReader", reader(["First page.", "", "Third page."]))
    parsed = parser.parse(tmp_path / "a.pdf", 7, "a.pdf")
    assert [(c.page_no, c.chunk_index, c.content) for c in parsed.chunks] == [(1, 0, "First page."), (3, 1, "Third page.")]
    monkeypatch.setattr(pypdf, "PdfReader", reader(["", ""]))
    with pytest.raises(ValueError, match="only pictures"):
        parser.parse(tmp_path / "a.pdf", 7, "a.pdf")
    with pytest.raises(ValueError, match="full version"):
        parser.parse(tmp_path / "a.docx", 7, "a.docx")


# ---------------------------------------------------------------------------
# Website served by the API
# ---------------------------------------------------------------------------

async def test_the_website_is_served_without_nginx(tmp_path):
    from app.core import website
    (tmp_path / "web" / "assets").mkdir(parents=True)
    (tmp_path / "web" / "index.html").write_text("<app>")
    (tmp_path / "web" / "assets" / "a.js").write_text("js")
    (tmp_path / "secret").write_text("secret")
    app = FastAPI()
    website.install(app, str(tmp_path / "web"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as c:
        page = await c.get("/w/1/c/5")
        assert page.text == "<app>" and "frame-ancestors 'none'" in page.headers["content-security-policy"]
        assert "immutable" in (await c.get("/assets/a.js")).headers["cache-control"]
        assert (await c.get("/api/v1/nothing")).status_code == 404
        assert (await c.get("/assets/old.js")).status_code == 404
        assert "secret" not in (await c.get("/%2e%2e/secret")).text


# ---------------------------------------------------------------------------
# The public demo
# ---------------------------------------------------------------------------

@pytest.fixture
async def site(env, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "SMARTRAG_DEMO", True)
    monkeypatch.setattr(settings, "BASE_DIR", tmp_path)
    async with env.sf() as db:
        await demo.ensure_sample_documents(db)

    async def visitor():
        r = await env.client.post("/api/v1/auth/demo")
        assert r.status_code == 201, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}
    env.visitor = visitor
    return env


async def _workspace_of(site, headers) -> int:
    (ws,) = (await site.client.get("/api/v1/workspaces", headers=headers)).json()
    assert ws["name"] == demo.WORKSPACE
    return ws["id"]


async def test_there_is_no_demo_unless_it_is_turned_on(env):  # noqa: F811
    assert (await env.client.post("/api/v1/auth/demo")).status_code == 404
    assert (await env.client.get("/api/v1/auth/config")).json()["demo"] is False


async def test_a_visitor_reads_and_changes_nothing(site):
    assert (await site.client.get("/api/v1/auth/config")).json()["demo"] is True
    h = await site.visitor()
    ws = await _workspace_of(site, h)
    docs = (await site.client.get(f"/api/v1/documents/workspace/{ws}", headers=h)).json()
    assert {d["original_filename"] for d in docs} == set(demo.FILES)
    starters = (await site.client.get(f"/api/v1/rag/chat/{ws}/suggestions/starters", headers=h)).json()["suggestions"]
    assert len(starters) == len(demo.STARTERS)

    for method, path, body in [
        ("POST", "/workspaces", {"name": "mine"}), ("PUT", f"/workspaces/{ws}", {"name": "x"}),
        ("DELETE", f"/workspaces/{ws}", None), ("DELETE", f"/documents/{docs[0]['id']}", None),
        ("POST", f"/rag/reindex/{docs[0]['id']}", None), ("POST", f"/rag/query/{ws}", {"question": "x"}),
        ("POST", f"/rag/chat/{ws}", {"message": "x"}), ("POST", f"/rag/debug-chat/{ws}", {"message": "x"}),
        ("POST", "/auth/tokens", {"name": "x"}), ("POST", "/auth/password", {"new_password": "Another-1234"}),
        ("POST", f"/rag/chat/{ws}/prompts", {"text": "x"}),
    ]:
        r = await site.client.request(method, f"/api/v1{path}", json=body, headers=h)
        assert r.status_code == 403 and "demo" in r.json()["detail"], (method, path, r.status_code, r.text)
    assert (await site.client.get("/api/v1/users", headers=h)).status_code == 403


async def test_visitors_do_not_see_each_other_and_cannot_become_administrator(site):
    a, b = await site.visitor(), await site.visitor()
    me = [(await site.client.get("/api/v1/auth/me", headers=h)).json() for h in (a, b)]
    assert me[0]["id"] != me[1]["id"] and not any(m["is_admin"] for m in me)
    r = await site.client.post("/api/v1/auth/register", json={"email": "x@y.zz", "password": "Some-Pass-123"})
    assert r.status_code == 403


async def test_questions_are_limited_per_visitor_and_for_all(site, monkeypatch):
    monkeypatch.setattr(settings, "SMARTRAG_DEMO_QUESTIONS_PER_VISITOR", 2)
    monkeypatch.setattr(settings, "SMARTRAG_DEMO_QUESTIONS_PER_DAY", 3)
    h1, h2, h3 = [await site.visitor() for _ in range(3)]
    ws = await _workspace_of(site, h1)
    ids = [(await site.client.get("/api/v1/auth/me", headers=h)).json()["id"] for h in (h1, h2, h3)]

    async def ask(h, message="hello", **more):
        return await site.client.post(f"/api/v1/rag/chat/{ws}/stream", json={"message": message, **more}, headers=h)

    async def asked(user, n, when=None):
        async with site.sf() as db:
            db.add_all([AuditLog(user_id=user, actor="guest", action=demo.QUESTION, method="POST", path="",
                                 status_code=200, ts=when or datetime.utcnow()) for i in range(n)])
            await db.commit()

    assert (await ask(h1, "x" * 1001)).status_code == 400
    assert (await ask(h1, history=[{"role": "user", "content": "x" * 20_001}])).status_code == 400
    await asked(ids[0], 5, datetime.utcnow() - timedelta(hours=30))  # yesterday does not count
    await asked(ids[0], 2)
    r = await ask(h1)
    assert r.status_code == 429 and "all demo questions" in r.json()["detail"]
    await asked(ids[1], 1)
    r = await ask(h3)
    assert r.status_code == 429 and "come back tomorrow" in r.json()["detail"]


async def test_deleting_chats_gives_no_new_questions(site, monkeypatch):
    monkeypatch.setattr(settings, "SMARTRAG_DEMO_QUESTIONS_PER_VISITOR", 2)
    h = await site.visitor()
    ws, me = await _workspace_of(site, h), (await site.client.get("/api/v1/auth/me", headers=h)).json()["id"]
    question = NS(message="hello", mode="quick", history=[])
    async with site.sf() as db:
        for i in range(2):
            await demo.check_question(db, me, question)
            db.add(ChatMessage(workspace_id=ws, message_id=f"m{i}", role="user", content="hello", user_id=me))
        await db.commit()
    assert (await site.client.delete(f"/api/v1/rag/chat/{ws}/history", headers=h)).status_code == 200
    r = await site.client.post(f"/api/v1/rag/chat/{ws}/stream", json={"message": "hello"}, headers=h)
    assert r.status_code == 429
    async with site.sf() as db:  # nor does the end of an account lower the count for all
        await demo.purge_guests(db, datetime.utcnow() + timedelta(hours=25))
        await db.rollback()
        db.add(User(email="late@demo.invalid", name="Guest", auth_provider=demo.GUEST, is_admin=False, is_active=True,
                    token_version=0, created_at=datetime.utcnow() - timedelta(hours=25)))
        await db.commit()
        late = (await db.execute(select(User.id).where(User.email == "late@demo.invalid"))).scalar_one()
        await demo.check_question(db, late, question)
        await demo.purge_guests(db)
        await db.commit()
        assert (await db.execute(select(func.count(AuditLog.id)).where(AuditLog.action == demo.QUESTION))).scalar() == 3
        await demo.purge_guests(db, datetime.utcnow() + timedelta(hours=25))
        assert (await db.execute(select(func.count(AuditLog.id)).where(AuditLog.action == demo.QUESTION))).scalar() == 0


async def test_visitors_are_forgotten_after_a_day_and_accounts_stay(site):
    await site.visitor()
    async with site.sf() as db:
        before = (await db.execute(select(func.count(User.id)).where(User.auth_provider != "demo"))).scalar()
        assert await demo.purge_guests(db) == 0
        assert await demo.purge_guests(db, datetime.utcnow() + timedelta(hours=25)) == 1
        await db.commit()
        assert (await db.execute(select(func.count(User.id)))).scalar() == before


async def test_a_restart_repairs_the_sample_documents_and_adds_nothing(site, tmp_path):
    async with site.sf() as db:
        docs = (await db.execute(select(Document))).scalars().all()
        docs[0].status = DocumentStatus.INDEXED
        await db.commit()
        for f in (tmp_path / "uploads").iterdir():  # a free host forgets files
            f.unlink()
        await demo.ensure_sample_documents(db)
        assert (await db.execute(select(func.count(Document.id)))).scalar() == len(demo.FILES)
    assert len(list((tmp_path / "uploads").iterdir())) == len(demo.FILES) - 1  # only what is not read yet


async def test_chat_without_an_ai_key_says_what_is_missing(env, monkeypatch):  # noqa: F811
    from app.services import llm
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GOOGLE_AI_API_KEY", "")
    monkeypatch.setattr(settings, "SMARTRAG_DEMO", True)
    llm.get_llm_provider.cache_clear()
    async with env.sf() as db:
        await demo.ensure_sample_documents(db)
    r = await env.client.post("/api/v1/auth/demo")
    h = {"Authorization": f"Bearer {r.json()['access_token']}"}
    ws = (await env.client.get("/api/v1/workspaces", headers=h)).json()[0]["id"]
    r = await env.client.post(f"/api/v1/rag/chat/{ws}/stream", json={"message": "hello"}, headers=h)
    assert r.status_code == 503 and "GOOGLE_AI_API_KEY" in r.json()["detail"]


def test_a_very_short_document_can_still_be_found():
    from app.services.chunk_dedup import deduplicate_chunks
    from app.services.models.parsed_document import EnrichedChunk

    def chunks(*texts):
        return [EnrichedChunk(content=t, chunk_index=i, source_file="a.md", document_id=1) for i, t in enumerate(texts)]
    long = "The pump in hall three must be checked every Monday by the night shift before nine."
    kept = lambda *t: [c.content for c in deduplicate_chunks(chunks(*t))[0]]  # noqa: E731
    assert kept("Red widget: 23 euro", "  ") == ["Red widget: 23 euro"]
    assert kept("Page 3", long) == [long]  # noise beside real text still goes
