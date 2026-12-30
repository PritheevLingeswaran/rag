"""
Set a user's password from the server, for example when the administrator forgot it.

    docker compose exec backend python -m app.set_password you@example.com
"""
from __future__ import annotations

import argparse
import asyncio
import getpass
import sys

from sqlalchemy import select, update

from app.core.auth import hash_password, password_problem
from app.core.database import AsyncSessionLocal, engine


async def set_password(email: str, password: str) -> str | None:
    """None when done, else what is wrong."""
    import app.models  # noqa: F401  (register all mappers)
    from app.models.auth import ApiToken, User

    problem = password_problem(password)
    if problem:
        return problem
    async with AsyncSessionLocal() as db:
        user = (await db.execute(select(User).where(User.email == email.strip().lower()))).scalar_one_or_none()
        if user is None:
            return "There is no account with this e-mail"
        user.password_hash = hash_password(password)
        user.token_version += 1  # sign out other sessions
        await db.execute(update(ApiToken).where(ApiToken.user_id == user.id).values(revoked=True))
        await db.commit()
    return None


async def _main(email: str, password: str) -> str | None:
    try:
        return await set_password(email, password)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set a user's password")
    parser.add_argument("email")
    email = parser.parse_args().email
    password = getpass.getpass("New password: ") if sys.stdin.isatty() else sys.stdin.readline().rstrip("\n")
    error = asyncio.run(_main(email, password))
    sys.exit(error or print("Password changed. Other sessions were signed out and API tokens cancelled."))
