"""
Standalone ingestion worker.

    python -m app.worker            # run forever
    python -m app.worker --once     # drain due jobs, then exit

Run it next to the API with SMARTRAG_INGESTION_WORKER_ENABLED=false on the API
to move parsing/embedding off the web process, or run several of them: jobs are
claimed with SKIP LOCKED, so workers never process the same job twice.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from pathlib import Path

from app.core import logs
from app.core.database import engine
from app.services.cleanup import remove_leftovers
from app.services.ingestion_queue import IngestionWorker

logs.setup()
logger = logging.getLogger("smartrag.worker")


async def main(once: bool, alive_file: Path | None = None) -> None:
    import app.models  # noqa: F401  (register all mappers)

    worker = IngestionWorker(alive_file=alive_file, cleanup=remove_leftovers)
    try:
        if once:
            await worker.recover_stale()
            await worker.run_until_idle(timeout=24 * 3600)
            return

        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:  # pragma: no cover (Windows)
                pass
        worker.start()
        await stop.wait()
        logger.info("Shutdown requested; requeueing unfinished jobs")
        await worker.stop()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="smart-rag ingestion worker")
    parser.add_argument("--once", action="store_true", help="process due jobs and exit")
    parser.add_argument("--alive-file", type=Path, help="touched every few seconds, for a health check")
    args = parser.parse_args()
    asyncio.run(main(args.once, args.alive_file))
