"""Serve the built website from the API (``SMARTRAG_WEB_DIR``), for installs
without nginx. Same rules as nginx.conf."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

PAGE_HEADERS = {
    "Cache-Control": "no-cache",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' data: https://fonts.gstatic.com; img-src 'self' data: blob:; connect-src 'self'; "
        "worker-src 'self' blob:; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"),
}


def install(app: FastAPI, folder: str) -> None:
    root = Path(folder).resolve()

    # Last route: only what no other route answers
    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def website(path: str):
        file = (root / path).resolve()
        if path and file.is_relative_to(root) and file.is_file():
            built = path.startswith("assets/")  # the name changes with the content
            return FileResponse(file, headers={"Cache-Control": "public, max-age=31536000, immutable"} if built else None)
        if path.startswith(("api/", "assets/", "static/")):
            raise HTTPException(404, "Not found")
        return FileResponse(root / "index.html", headers=PAGE_HEADERS)
