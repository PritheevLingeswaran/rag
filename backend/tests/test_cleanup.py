"""What is left of deleted documents is removed, and nothing else."""
import json
import os
import time
from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.models import Document, KnowledgeBase
from app.models.document import DocumentImage, DocumentStatus
from app.services import cleanup, file_search, ingestion_queue, vector_store
from app.services import knowledge_graph_service as kgs


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "BASE_DIR", tmp_path)
    missing: list[tuple] = []
    monkeypatch.setattr(vector_store, "get_vector_store", lambda ws: SimpleNamespace(
        delete_missing=lambda existing, newest: missing.append((ws, existing, newest)) or 0))
    return SimpleNamespace(dir=tmp_path, missing=missing)


class FakeRag:
    """LightRAG as far as deleting goes."""

    def __init__(self, status="success"):
        self.deleted, self.closed, self.status = [], False, status

    async def adelete_by_doc_id(self, doc_id, delete_llm_cache=False):
        assert delete_llm_cache  # it holds text of the document
        self.deleted.append(doc_id)
        return SimpleNamespace(status=self.status, message="")

    async def finalize_storages(self):
        self.closed = True


def graph_of(stores, workspace_id, *keys):
    folder = stores.dir / "data" / "lightrag" / f"kb_{workspace_id}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kv_store_doc_status.json").write_text(json.dumps({k: {"status": "processed"} for k in keys}))
    return folder


async def make(sf, n):
    async with sf() as db:
        kb = KnowledgeBase(name="kb")
        db.add(kb)
        await db.flush()
        docs = [Document(workspace_id=kb.id, filename=f"{kb.id}-{i}", original_filename=f"{i}.md", file_type="md",
                         file_size=1, status=DocumentStatus.INDEXED, markdown_content=f"text {i}") for i in range(n)]
        db.add_all(docs)
        await db.commit()
        return kb.id, [d.id for d in docs]


async def delete(sf, document_id):
    async with sf() as db:
        await db.delete(await db.get(Document, document_id))
        await db.commit()


async def test_a_deleted_document_leaves_the_graph_the_vectors_and_the_text_copy(pg_sessionmaker, stores, monkeypatch):
    sf = pg_sessionmaker
    ws, (keep, gone) = await make(sf, 2)
    other_ws, (other,) = await make(sf, 1)
    async with sf() as db:
        await file_search.sync_document_mirror(db, ws)
    copies = stores.dir / "data" / "files" / f"kb_{ws}" / "docs"
    assert len(list(copies.iterdir())) == 2
    graph_of(stores, ws, f"document-{keep}", f"document-{gone}", "doc-old")
    graph_of(stores, other_ws, f"document-{other}")
    rag = FakeRag()

    async def opened(self):
        return rag
    monkeypatch.setattr(kgs.KnowledgeGraphService, "_open", opened)

    await cleanup.remove_leftovers(sf)
    assert rag.deleted == []  # nothing is gone yet

    await delete(sf, gone)
    await cleanup.remove_leftovers(sf)
    assert rag.deleted == [f"document-{gone}"] and rag.closed
    assert [f.read_text() for f in copies.iterdir()] == ["text 0"]
    assert stores.missing[-2:] == [(ws, {keep}, other), (other_ws, {other}, other)]


async def test_the_graph_folder_goes_with_the_last_document(pg_sessionmaker, stores):
    ws, (only,) = await make(pg_sessionmaker, 1)
    await make(pg_sessionmaker, 1)
    folder = graph_of(stores, ws, f"document-{only}", "dup-1234")
    await delete(pg_sessionmaker, only)
    await cleanup.remove_leftovers(pg_sessionmaker)
    assert not folder.exists()


async def test_a_store_that_is_down_does_not_stop_the_others(pg_sessionmaker, stores, monkeypatch):
    ws, (only,) = await make(pg_sessionmaker, 1)
    folder = graph_of(stores, ws, f"document-{only}")
    await delete(pg_sessionmaker, only)
    await make(pg_sessionmaker, 1)

    def down(ws):
        raise OSError("no route")
    monkeypatch.setattr(vector_store, "get_vector_store", down)
    await cleanup.remove_leftovers(pg_sessionmaker)
    assert not folder.exists()


async def test_an_empty_database_removes_nothing(pg_sessionmaker, stores):
    folder = graph_of(stores, 7, "document-1")
    await cleanup.remove_leftovers(pg_sessionmaker)
    assert folder.exists() and stores.missing == []


async def test_only_old_pictures_nobody_knows_are_removed(pg_sessionmaker, stores):
    ws, (doc,) = await make(pg_sessionmaker, 1)
    async with pg_sessionmaker() as db:
        db.add(DocumentImage(document_id=doc, image_id="known", file_path="x"))
        await db.commit()
    folder = stores.dir / "data" / "docling" / f"kb_{ws}" / "images"
    folder.mkdir(parents=True)
    for name, age in (("known", 100), ("lost", 100), ("new", 0)):
        (folder / f"{name}.png").write_bytes(b"x")
        os.utime(folder / f"{name}.png", (time.time() - age * 3600,) * 2)
    await cleanup.remove_leftovers(pg_sessionmaker)
    assert {f.stem for f in folder.iterdir()} == {"known", "new"}


def test_vectors_of_missing_documents_are_selected_up_to_the_newest():
    asked = []
    vs = vector_store.VectorStore(1)
    vs._collection = SimpleNamespace(
        get=lambda where, include: asked.append(where) or {"ids": ["a", "b"]},
        delete=lambda ids: asked.append(ids))
    assert vs.delete_missing({5, 3}, 9) == 2
    assert asked == [{"$and": [{"document_id": {"$lte": 9}}, {"document_id": {"$nin": [3, 5]}}]}, ["a", "b"]]
    vs.delete_missing(set(), 9)  # ChromaDB refuses an empty list
    assert asked[2] == {"document_id": {"$lte": 9}}


async def test_the_worker_runs_the_cleanup(pg_sessionmaker, monkeypatch):
    import asyncio
    ran = asyncio.Event()

    async def clean(sf):
        ran.set()
    monkeypatch.setattr(ingestion_queue, "CLEANUP_SECONDS", 0)
    monkeypatch.setattr(settings, "NEXUSRAG_INGESTION_POLL_SECONDS", 0.05)
    worker = ingestion_queue.IngestionWorker(pg_sessionmaker, cleanup=clean)
    worker.start()
    await asyncio.wait_for(ran.wait(), 5)
    await worker.stop()


class IngestRag(FakeRag):
    def __init__(self, before, after):
        super().__init__()
        self.records, self.after, self.inserted = [before, after], after, []
        self.doc_status = SimpleNamespace(get_by_id=self._get)

    async def _get(self, key):
        return self.records.pop(0)

    async def ainsert(self, text, ids):
        self.inserted.append((text, ids))


@pytest.mark.parametrize("before,after,ok", [
    (None, {"status": "processed"}, True),
    ({"status": "processed"}, {"status": "processed"}, True),   # read again: the old facts go first
    (None, None, True),                                         # the same text is already there
    (None, {"status": "failed", "error_msg": "no answer"}, False),
])
async def test_reading_a_document_into_the_graph(tmp_path, monkeypatch, before, after, ok):
    monkeypatch.setattr(settings, "BASE_DIR", tmp_path)
    rag = IngestRag(before, after)

    async def opened(self):
        return rag
    monkeypatch.setattr(kgs.KnowledgeGraphService, "_open", opened)
    kg = kgs.KnowledgeGraphService(1)
    if ok:
        await kg.ingest(4, "text")
    else:
        with pytest.raises(RuntimeError, match="no answer"):
            await kg.ingest(4, "text")
    assert rag.inserted == [("text", ["document-4"])] and rag.closed
    assert rag.deleted == (["document-4"] if before else [])
