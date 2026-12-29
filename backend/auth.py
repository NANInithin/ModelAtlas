"""Provisioned accounts and revocable browser sessions for ModelAtlas."""

from __future__ import annotations

import argparse
import hashlib
import re
import secrets
import sqlite3
from contextlib import closing
from getpass import getpass
from pathlib import Path
from threading import BoundedSemaphore
from time import time
from typing import Annotated

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field, SecretStr, StringConstraints, TypeAdapter, ValidationError

from . import config as settings

router = APIRouter(prefix="/api/auth", tags=["Account"])
SESSION_SECONDS = 8 * 60 * 60
ATTEMPT_SECONDS = 60
ATTEMPT_LIMIT = 8
TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{43}")
PASSWORD_HASHER = PasswordHasher()
PASSWORD_SLOTS = BoundedSemaphore(2)
Email = Annotated[str, StringConstraints(strip_whitespace=True, max_length=254, pattern=r"^[^@\s]+@[^@\s]+$")]


class LoginRequest(BaseModel):
    email: Email
    password: SecretStr = Field(min_length=1, max_length=128)


class SessionStatus(BaseModel):
    email: str | None = None


def _database() -> Path:
    return settings.accounts_database()


def _cookie_name() -> str:
    return "__Host-modelatlas-session" if settings.SESSION_SECURE else "modelatlas-session"


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def _request_session(request: Request) -> str | None:
    token = request.cookies.get(_cookie_name(), "")
    return _token_digest(token) if TOKEN_RE.fullmatch(token) else None


def _require_same_origin(request: Request) -> None:
    # A browser must preflight this header on cross-origin requests. Reject
    # disallowed origins explicitly as well, including other naninithin.me sites.
    origin = request.headers.get("origin")
    if request.headers.get("x-modelatlas-request") != "1" or (
        origin is not None and origin not in settings.CORS_ORIGINS
    ):
        raise HTTPException(403, "This action must be requested from ModelAtlas.")


def session_email(request: Request) -> str | None:
    token = _request_session(request)
    database = _database()
    if token is None or not database.is_file():
        return None
    with closing(sqlite3.connect(database)) as db:
        row = db.execute(
            "SELECT email FROM sessions WHERE token_digest = ? AND expires_at > ?", (token, int(time()))
        ).fetchone()
    return row[0] if row is not None else None


def require_account(request: Request) -> str:
    """Email of the signed-in account, or 401.  The request must come from ModelAtlas."""

    email = session_email(request)
    if email is None:
        raise HTTPException(401, "Sign in to use this feature.")
    _require_same_origin(request)
    return email


def require_session(request: Request) -> None:
    require_account(request)


def set_password(email: str, password: str) -> None:
    """Provision an account or rotate its password and revoke its sessions."""
    email = TypeAdapter(Email).validate_python(email).casefold()
    if not 15 <= len(password) <= 128:
        raise ValueError("Use a password of 15 to 128 characters.")
    password_hash = PASSWORD_HASHER.hash(password)
    database = _database()
    database.parent.mkdir(parents=True, exist_ok=True)
    database.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(database)) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS accounts (
                email TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                attempt_until INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_digest TEXT PRIMARY KEY,
                email TEXT NOT NULL,
                expires_at INTEGER NOT NULL
            );
        """)
        db.execute(
            """INSERT INTO accounts (email, password_hash) VALUES (?, ?)
               ON CONFLICT(email) DO UPDATE SET password_hash = excluded.password_hash,
                   attempts = 0, attempt_until = 0""",
            (email, password_hash),
        )
        db.execute("DELETE FROM sessions WHERE email = ?", (email,))


@router.get("/session")
def get_session(request: Request, response: Response) -> SessionStatus:
    response.headers["Cache-Control"] = "no-store"
    return SessionStatus(email=session_email(request))


@router.post("/login")
def login(payload: LoginRequest, request: Request, response: Response) -> SessionStatus:
    _require_same_origin(request)
    email = payload.email.casefold()
    database = _database()
    invalid_credentials = HTTPException(
        401, "Email or password is incorrect. Try again in a minute if you made several attempts."
    )
    if not database.is_file():
        raise invalid_credentials
    if not PASSWORD_SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Sign-in is busy. Try again shortly.", headers={"Retry-After": "2"})
    try:
        now = int(time())
        with closing(sqlite3.connect(database)) as db:
            with db:
                row = db.execute(
                    """UPDATE accounts SET
                         attempts = CASE WHEN attempt_until <= :now THEN 1 ELSE attempts + 1 END,
                         attempt_until = CASE WHEN attempt_until <= :now THEN :until ELSE attempt_until END
                       WHERE email = :email AND (attempt_until <= :now OR attempts < :limit)
                       RETURNING password_hash""",
                    {"now": now, "until": now + ATTEMPT_SECONDS, "email": email, "limit": ATTEMPT_LIMIT},
                ).fetchone()
            if row is None:
                raise invalid_credentials
            try:
                PASSWORD_HASHER.verify(row[0], payload.password.get_secret_value())
            except VerifyMismatchError:
                raise invalid_credentials from None

            token = secrets.token_urlsafe(32)
            with db:
                updated = db.execute(
                    "UPDATE accounts SET attempts = 0, attempt_until = 0 WHERE email = ? AND password_hash = ?",
                    (email, row[0]),
                )
                if updated.rowcount != 1:
                    raise invalid_credentials
                db.execute(
                    "DELETE FROM sessions WHERE expires_at <= ? OR token_digest = ?", (now, _request_session(request))
                )
                db.execute(
                    "INSERT INTO sessions (token_digest, email, expires_at) VALUES (?, ?, ?)",
                    (_token_digest(token), email, now + SESSION_SECONDS),
                )
    finally:
        PASSWORD_SLOTS.release()

    response.set_cookie(
        _cookie_name(), token, max_age=SESSION_SECONDS, secure=settings.SESSION_SECURE, httponly=True, samesite="strict",
    )
    response.headers["Cache-Control"] = "no-store"
    return SessionStatus(email=email)


@router.post("/logout", status_code=204)
def logout(request: Request) -> Response:
    _require_same_origin(request)
    token = _request_session(request)
    database = _database()
    if token is not None and database.is_file():
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("DELETE FROM sessions WHERE token_digest = ?", (token,))
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(_cookie_name(), secure=settings.SESSION_SECURE, httponly=True, samesite="strict")
    return response


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision a ModelAtlas account or rotate its password.")
    parser.add_argument("email")
    args = parser.parse_args()
    password = getpass("New ModelAtlas password (15–128 characters): ")
    if password != getpass("Confirm password: "):
        parser.exit(1, "Passwords do not match.\n")
    try:
        set_password(args.email, password)
    except ValidationError:
        parser.exit(1, "Enter a valid email address.\n")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    print("ModelAtlas account password saved.")


if __name__ == "__main__":
    main()
