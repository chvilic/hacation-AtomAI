import argparse
from contextlib import closing
from dataclasses import dataclass
import hashlib
import hmac
import re
import secrets
import sqlite3
import time

from save_scene import open_writable_database


SESSION_COOKIE = "atomai_session"
SESSION_TTL_SECONDS = 7 * 24 * 60 * 60
PASSWORD_ITERATIONS = 600_000


@dataclass(frozen=True)
class User:
    id: int
    username: str


def normalize_username(username):
    return username.strip().lower()


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS)


def register_user(username, password):
    username = normalize_username(username)
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", username):
        raise ValueError("Логин должен содержать от 3 до 32 латинских букв, цифр, точек, дефисов или подчёркиваний.")
    if not 10 <= len(password) <= 128:
        raise ValueError("Пароль должен содержать от 10 до 128 символов.")

    salt = secrets.token_bytes(16)
    digest = password_hash(password, salt)
    try:
        with closing(open_writable_database()) as connection, connection:
            cursor = connection.execute(
                "INSERT INTO users (username, password_salt, password_hash) VALUES (?, ?, ?)",
                (username, salt, digest),
            )
            return User(cursor.lastrowid, username)
    except sqlite3.IntegrityError as error:
        raise ValueError("Этот логин уже занят.") from error


def authenticate_user(username, password):
    if not 10 <= len(password) <= 128:
        return None
    with closing(open_writable_database()) as connection:
        row = connection.execute(
            "SELECT id, username, password_salt, password_hash FROM users WHERE username = ?",
            (normalize_username(username),),
        ).fetchone()
    salt = row[2] if row else bytes(16)
    digest = row[3] if row else bytes(32)
    if hmac.compare_digest(password_hash(password, salt), digest) and row:
        return User(row[0], row[1])
    return None


def find_user(username):
    with closing(open_writable_database()) as connection:
        row = connection.execute(
            "SELECT id, username FROM users WHERE username = ?", (normalize_username(username),)
        ).fetchone()
    return User(*row) if row else None


def session_hash(token):
    return hashlib.sha256(token.encode("utf-8")).digest()


def start_session(user_id):
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with closing(open_writable_database()) as connection, connection:
        connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        connection.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (session_hash(token), user_id, now + SESSION_TTL_SECONDS),
        )
    return token


def session_user(token):
    if not token or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        return None
    with closing(open_writable_database()) as connection:
        row = connection.execute(
            """
            SELECT users.id, users.username
            FROM sessions JOIN users ON users.id = sessions.user_id
            WHERE sessions.token_hash = ? AND sessions.expires_at > ?
            """,
            (session_hash(token), int(time.time())),
        ).fetchone()
    return User(*row) if row else None


def end_session(token):
    if token:
        with closing(open_writable_database()) as connection, connection:
            connection.execute("DELETE FROM sessions WHERE token_hash = ?", (session_hash(token),))


def claim_legacy_history(user_id):
    with closing(open_writable_database()) as connection, connection:
        cursor = connection.execute(
            """
            INSERT INTO scene_owners (scene_id, user_id)
            SELECT s.id, ? FROM scenes AS s
            LEFT JOIN scene_owners AS ownership ON ownership.scene_id = s.id
            WHERE ownership.scene_id IS NULL
            """,
            (user_id,),
        )
        return cursor.rowcount


if __name__ == "__main__":
    from init_db import init_database

    parser = argparse.ArgumentParser()
    parser.add_argument("--claim-legacy", required=True, metavar="ЛОГИН", help="Назначить старую историю существующему аккаунту")
    args = parser.parse_args()
    init_database()
    user = find_user(args.claim_legacy)
    if user is None:
        parser.error("Сначала зарегистрируйте этот аккаунт в AtomAI.")
    print(f"Записей назначено: {claim_legacy_history(user.id)}.")
