"""
Read all documents again and rebuild their search data and knowledge graph, for
example after changing an embedding model. The documents themselves stay.

    docker compose exec backend python -m app.reindex            # every workspace
    docker compose exec backend python -m app.reindex 2 5        # only these
"""
from __future__ import annotations

import argparse
import asyncio

from sqlalchemy import select

from app.core.database import AsyncSessionLocal, engine
from app.services.ingestion_queue import enqueue_workspace_reindex


async def main(workspace_ids: list[int]) -> None:
    import app.models  # noqa: F401  (register all mappers)
    from app.models.knowledge_base import KnowledgeBase

    try:
        async with AsyncSessionLocal() as db:
            found = (await db.execute(select(KnowledgeBase.id, KnowledgeBase.name).order_by(KnowledgeBase.id))).all()
            for workspace_id, name in found:
                if not workspace_ids or workspace_id in workspace_ids:
                    queued = await enqueue_workspace_reindex(db, workspace_id)
                    print(f"{name} ({workspace_id}): {len(queued)} document(s) will be read again")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the search data")
    parser.add_argument("workspace_id", type=int, nargs="*", help="none = every workspace")
    asyncio.run(main(parser.parse_args().workspace_id))
