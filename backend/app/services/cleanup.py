"""Remove what is left of deleted documents.

Deleting a document removes its row, its file and its search data at once. The
rest cannot go in that request: only the ingestion worker may write the
knowledge graph, and a document can be deleted while it is being read or while
ChromaDB is down. The worker therefore compares every store with the documents
that exist, once a minute.

Only workspaces that are in the database are looked at, so an empty database
removes nothing. Uploaded files are never touched here: everything removed can be
made again from them with `python -m app.reindex`.
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from sqlalchemy import select

from app.core.config import settings
from app.models.document import Document, DocumentImage
from app.models.knowledge_base import KnowledgeBase

logger = logging.getLogger(__name__)

# A file younger than this may belong to a document that is still being saved
FILE_MIN_AGE_SECONDS = 24 * 3600


async def remove_leftovers(session_factory) -> None:
    async with session_factory() as db:
        workspaces = (await db.execute(select(KnowledgeBase.id))).scalars().all()
        for workspace_id in workspaces:
            for clean in (_graph, _vectors, _mirror, _images):
                try:
                    await clean(db, workspace_id)
                except Exception as e:  # tried again in the next round
                    logger.warning("Cleanup of workspace %s (%s) failed: %r", workspace_id, clean.__name__, e)
                    await db.rollback()


async def _existing(db, workspace_id: int) -> set[int]:
    return set((await db.execute(select(Document.id).where(Document.workspace_id == workspace_id))).scalars())


async def _graph(db, workspace_id: int) -> None:
    from app.services.knowledge_graph_service import KnowledgeGraphService

    kg = KnowledgeGraphService(workspace_id)
    stored = await kg.document_ids()  # before the query: a document added since then is not "gone"
    if stored and (gone := stored - await _existing(db, workspace_id)):
        await kg.remove_documents(gone)


async def _vectors(db, workspace_id: int) -> None:
    from app.services.vector_store import get_vector_store

    newest = (await db.execute(select(Document.id).order_by(Document.id.desc()).limit(1))).scalar()
    if newest is None:
        return
    existing = await _existing(db, workspace_id)
    removed = await asyncio.to_thread(get_vector_store(workspace_id).delete_missing, existing, newest)
    if removed:
        logger.info("Removed %d leftover chunk(s) of deleted documents from workspace %s", removed, workspace_id)


async def _mirror(db, workspace_id: int) -> None:
    from app.services.file_search import mirrored_document_ids, sync_document_mirror

    if mirrored_document_ids(workspace_id) - await _existing(db, workspace_id):
        await sync_document_mirror(db, workspace_id)


async def _images(db, workspace_id: int) -> None:
    folder: Path = settings.BASE_DIR / "data" / "docling" / f"kb_{workspace_id}" / "images"
    old = [f for f in folder.glob("*") if time.time() - f.stat().st_mtime > FILE_MIN_AGE_SECONDS]
    if not old:
        return
    known = set((await db.execute(
        select(DocumentImage.image_id).join(Document, Document.id == DocumentImage.document_id)
        .where(Document.workspace_id == workspace_id))).scalars())
    for f in old:
        if f.stem not in known:
            f.unlink(missing_ok=True)
