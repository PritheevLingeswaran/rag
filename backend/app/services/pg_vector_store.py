"""Vectors in Postgres, for small installs without ChromaDB (``SMARTRAG_VECTOR_STORE=postgres``).

Only the vector is stored here. Text and metadata are read from
``document_chunks``, which holds every chunk anyway. A search reads all vectors
of the workspace and compares them in memory.
"""
# shortcut: fine up to some 10,000 chunks per workspace; use ChromaDB beyond that
from __future__ import annotations

import logging
from functools import lru_cache
from types import SimpleNamespace
from typing import Sequence

import numpy as np
from sqlalchemy import Column, ForeignKey, Integer, LargeBinary, MetaData, String, Table, create_engine, delete, select
from sqlalchemy.dialects.postgresql import insert

from app.core.config import settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.lexical_search import where_to_sql
from app.services.vector_store import EmbeddingModelChanged

logger = logging.getLogger(__name__)

# Its own MetaData: created on first use, so installs with ChromaDB never have it
_meta = MetaData()
VECTORS = Table(
    "chunk_vectors", _meta,
    Column("id", String(100), primary_key=True),
    Column("workspace_id", Integer, nullable=False, index=True),
    # deleted with the document
    Column("document_id", Integer, ForeignKey(Document.__table__.c.id, ondelete="CASCADE"), nullable=False, index=True),
    Column("embedding", LargeBinary, nullable=False),  # float32, length 1
)


@lru_cache(maxsize=1)
def _engine():
    """The callers run in worker threads, so this is an ordinary (sync) connection."""
    engine = create_engine(settings.DATABASE_URL.replace("+asyncpg", "+psycopg").replace("ssl=require", "sslmode=require"),
                           pool_size=2, max_overflow=2, pool_pre_ping=True, pool_recycle=240)
    VECTORS.create(engine, checkfirst=True)
    return engine


def _pack(vector: Sequence[float]) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float32)
    return v / (np.linalg.norm(v) or 1.0)


class PostgresVectorStore:
    """Same interface as ``VectorStore``."""

    # The keyword search copies missing chunks from ChromaDB; here there is nothing to copy
    collection = SimpleNamespace(get=lambda **_: {"ids": []})

    def __init__(self, workspace_id: int):
        self.workspace_id = workspace_id

    def _mine(self):
        return VECTORS.c.workspace_id == self.workspace_id

    def check_dimension(self, dimension: int) -> None:
        with _engine().connect() as c:
            raw = c.execute(select(VECTORS.c.embedding).where(self._mine()).limit(1)).scalar()
        if raw is not None and len(raw) != dimension * 4:
            raise EmbeddingModelChanged(EmbeddingModelChanged.HELP)

    def add_documents(self, ids, embeddings, documents, metadatas=None) -> None:
        if not ids:
            return
        rows = [{"id": i, "workspace_id": self.workspace_id, "document_id": int(m["document_id"]),
                 "embedding": _pack(e).tobytes()} for i, e, m in zip(ids, embeddings, metadatas)]
        stmt = insert(VECTORS)
        with _engine().begin() as c:
            c.execute(stmt.on_conflict_do_update(index_elements=["id"], set_={"embedding": stmt.excluded.embedding}), rows)

    def query(self, query_embedding, n_results: int = 5, where: dict | None = None, include=None) -> dict:
        with _engine().connect() as c:
            rows = c.execute(
                select(VECTORS.c.id, VECTORS.c.embedding)
                .join(DocumentChunk, DocumentChunk.id == VECTORS.c.id)
                .where(self._mine(), where_to_sql(where))).all()
            if not rows:
                return {"ids": [], "documents": [], "metadatas": [], "distances": []}
            matrix = np.frombuffer(b"".join(r.embedding for r in rows), dtype=np.float32).reshape(len(rows), -1)
            q = _pack(query_embedding)
            if matrix.shape[1] != q.shape[0]:
                logger.warning("Workspace %s was indexed with another embedding model", self.workspace_id)
                return {"ids": [], "documents": [], "metadatas": [], "distances": []}
            distance = 1.0 - matrix @ q
            best = np.argsort(distance, kind="stable")[:n_results]
            ids = [rows[i].id for i in best]
            found = self._chunks(c, ids)
        return {**found, "distances": [float(distance[i]) for i in best]}

    @staticmethod
    def _chunks(c, ids: Sequence[str]) -> dict:
        by_id = {r.id: r for r in c.execute(
            select(DocumentChunk.id, DocumentChunk.content, DocumentChunk.meta.label("meta")).where(DocumentChunk.id.in_(ids)))}
        ids = [i for i in ids if i in by_id]
        return {"ids": ids, "documents": [by_id[i].content for i in ids], "metadatas": [by_id[i].meta or {} for i in ids]}

    def get_by_ids(self, ids: Sequence[str]) -> dict:
        with _engine().connect() as c:
            return self._chunks(c, list(ids))

    def delete_by_document_id(self, document_id: int) -> None:
        with _engine().begin() as c:
            c.execute(delete(VECTORS).where(VECTORS.c.document_id == document_id))

    def delete_missing(self, existing: set[int], newest: int) -> int:
        return 0  # the database removes them with the document

    def delete_collection(self) -> None:
        with _engine().begin() as c:
            c.execute(delete(VECTORS).where(self._mine()))

    def count(self) -> int:
        from sqlalchemy import func
        with _engine().connect() as c:
            return c.execute(select(func.count()).select_from(VECTORS).where(self._mine())).scalar_one()
