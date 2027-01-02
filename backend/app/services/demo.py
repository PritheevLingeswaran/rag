"""Public demo (``SMARTRAG_DEMO=true``): visitors try the app without an account.

Everyone who presses "Try the demo" gets an account of their own, so visitors do
not see each other's chats. It can read the sample documents and ask questions;
``refuse_guest`` turns every other change away. Questions are limited per visitor
and for all together, because they cost requests of the AI plan. Accounts and
chats are deleted after a day (``purge_guests``).
"""
from __future__ import annotations

import logging
import re
import secrets
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import HTTPException, status
from sqlalchemy import delete, func, select

from app.core.config import settings
from app.models.auth import AuditLog, User, WorkspaceMember
from app.models.chat import Chat
from app.models.chat_message import ChatMessage
from app.models.document import Document, DocumentStatus
from app.models.knowledge_base import KnowledgeBase
from app.models.notification import UserPreference

logger = logging.getLogger(__name__)

GUEST = "demo"  # User.auth_provider
GUEST_HOURS = 24
QUESTION = "demo.question"  # AuditLog.action: one row per question, which visitors cannot delete
MAX_QUESTION, MAX_HISTORY = 1000, 20_000  # characters
WORKSPACE = "Sample company reports"
DOCUMENTS = settings.BASE_DIR / "eval" / "corpus"
FILES = ("helios_annual_report_2024.md", "borealis_annual_report_2024.md", "atlas7_service_manual.md")
STARTERS = (
    ("Compare the 2024 revenue growth of Helios and Borealis", 0),
    ("What does error E-4012 on the Atlas-7 mean, and how do I fix it?", 2),
    ("What revenue growth does Helios need to reach its 2025 target?", 0),
    ("Which companies depend on a single supplier, and for what?", 1),
)

# What a guest may change: their own chats and settings
_GUEST_WRITES = re.compile(
    r"^/api/v1/(rag/chat/\d+/(stream|rate|history|chats/\d+)|me/preferences|notifications/\w+|auth/logout)$")


def refuse_guest(method: str, path: str) -> None:
    if method in ("GET", "HEAD", "OPTIONS") or _GUEST_WRITES.match(path):
        return
    raise HTTPException(status.HTTP_403_FORBIDDEN, "This is a demo: you can ask questions, but not change anything.")


async def check_question(db, user_id: int, request) -> None:
    if len(request.message) > MAX_QUESTION or request.mode == "research":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Please ask a shorter question in the demo.")
    if sum(len(m.content) for m in request.history) > MAX_HISTORY:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "This chat is long enough for the demo. Please start a new one.")
    since = datetime.utcnow() - timedelta(hours=24)
    asked = select(func.count()).select_from(AuditLog).where(AuditLog.action == QUESTION, AuditLog.ts > since)
    if (await db.execute(asked.where(AuditLog.user_id == user_id))).scalar_one() >= settings.SMARTRAG_DEMO_QUESTIONS_PER_VISITOR:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                            "You have used all demo questions for today. Thank you for trying smart-rag!")
    if (await db.execute(asked)).scalar_one() >= settings.SMARTRAG_DEMO_QUESTIONS_PER_DAY:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                            "The demo has reached its limit for today. Please come back tomorrow.")
    db.add(AuditLog(user_id=user_id, actor="guest", action=QUESTION, method="POST", path="", status_code=200))
    await db.commit()


async def new_guest(db) -> User:
    ws = (await db.execute(select(KnowledgeBase.id).where(KnowledgeBase.name == WORKSPACE))).scalar()
    if ws is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The demo is still starting. Try again in a minute.")
    user = User(email=f"guest-{secrets.token_hex(8)}@demo.invalid", name="Guest", auth_provider=GUEST,
                is_admin=False, is_active=True, token_version=0, last_login_at=datetime.utcnow())
    db.add(user)
    await db.flush()
    db.add(WorkspaceMember(workspace_id=ws, user_id=user.id, role="viewer"))
    await db.commit()
    await db.refresh(user)
    return user


async def purge_guests(db, now: datetime | None = None) -> int:
    before = (now or datetime.utcnow()) - timedelta(hours=GUEST_HOURS)
    old = (await db.execute(select(User.id).where(
        User.auth_provider == GUEST, User.created_at < before))).scalars().all()
    for model in (ChatMessage, Chat, WorkspaceMember):
        await db.execute(delete(model).where(model.user_id.in_(old)))
    await db.execute(delete(AuditLog).where(AuditLog.user_id.in_(old), AuditLog.action != QUESTION))
    await db.execute(delete(AuditLog).where(AuditLog.action == QUESTION, AuditLog.ts < before))  # still count today
    await db.execute(delete(UserPreference).where(UserPreference.owner.in_([f"user:{i}" for i in old])))
    await db.execute(delete(User).where(User.id.in_(old)))
    return len(old)


async def ensure_admin(db) -> int:
    """The administrator. Always made: the first person to sign up would
    become it otherwise."""
    from app.core.auth import hash_password, password_problem, verify_password

    email = settings.SMARTRAG_ADMIN_EMAIL.strip().lower() or "owner@demo.invalid"
    password = settings.SMARTRAG_ADMIN_PASSWORD
    user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if user is None:
        user = User(email=email, name="Administrator", auth_provider="local", is_admin=True, is_active=True,
                    token_version=0)
        db.add(user)
    if password and (problem := password_problem(password)):
        logger.error("SMARTRAG_ADMIN_PASSWORD is not used: %s", problem)
    elif password and not verify_password(password, user.password_hash):  # new, or changed in the settings
        user.password_hash = hash_password(password)
        user.token_version += 1
    await db.commit()
    await db.refresh(user)
    return user.id


async def ensure_sample_documents(db) -> None:
    """The demo workspace with its documents. Runs at every start: a free host
    forgets files, and a document may have been interrupted while it was read."""
    from app.services.ingestion_queue import enqueue, upload_path, wake_workers

    owner = await ensure_admin(db)
    ws = (await db.execute(select(KnowledgeBase).where(KnowledgeBase.name == WORKSPACE))).scalar_one_or_none()
    if ws is None:
        ws = KnowledgeBase(name=WORKSPACE, created_by=owner,
                           description="Made-up companies, for trying smart-rag")
        db.add(ws)
        await db.flush()
    docs = {d.original_filename: d for d in (await db.execute(
        select(Document).where(Document.workspace_id == ws.id))).scalars()}
    for name in FILES:
        source: Path = DOCUMENTS / name
        doc = docs.get(name)
        if doc is None:
            doc = Document(workspace_id=ws.id, filename=f"demo-{name}", original_filename=name, file_type="md",
                           file_size=source.stat().st_size, status=DocumentStatus.PENDING, uploaded_by=owner)
            db.add(doc)
            await db.flush()
        if doc.status != DocumentStatus.INDEXED:
            upload_path(doc.filename).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, upload_path(doc.filename))
            await enqueue(db, doc)
    await db.commit()
    wake_workers()


async def starters(db, workspace_id: int) -> list[dict]:
    from app.services.document_names import derive_display_name

    docs = {d.original_filename: d for d in (await db.execute(
        select(Document).where(Document.workspace_id == workspace_id))).scalars()}
    return [{"text": text, "rank": None, "relevance": None,
             "basis": {"document_id": docs[FILES[n]].id, "doc_name": derive_display_name(FILES[n]),
                       "page_no": None, "heading": "", "chunk_index": None}}
            for text, n in STARTERS if FILES[n] in docs]
