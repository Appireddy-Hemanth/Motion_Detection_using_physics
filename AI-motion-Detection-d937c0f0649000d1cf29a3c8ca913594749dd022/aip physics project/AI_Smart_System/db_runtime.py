"""Runtime DB abstraction for SQLite/PostgreSQL in service components."""

import os
import sqlite3
from pathlib import Path

DB_BACKEND = os.getenv("DB_BACKEND", "sqlite").strip().lower()
APP_DB_PATH = os.getenv("APP_DB_PATH", str(Path(__file__).resolve().parent / "events.db"))
POSTGRES_DSN = os.getenv("POSTGRES_DSN", "")


def _to_pg_sql(sql_text: str) -> str:
    out = []
    i = 0
    while i < len(sql_text):
        ch = sql_text[i]
        if ch == "?":
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def get_connection():
    if DB_BACKEND == "postgres":
        import psycopg2  # type: ignore

        if not POSTGRES_DSN:
            raise RuntimeError("POSTGRES_DSN is required when DB_BACKEND=postgres")
        conn = psycopg2.connect(POSTGRES_DSN)
        conn.autocommit = False
        return conn

    return sqlite3.connect(APP_DB_PATH)


def execute(sql_text, params=()):
    conn = get_connection()
    cur = conn.cursor()
    if DB_BACKEND == "postgres":
        cur.execute(_to_pg_sql(sql_text), params)
    else:
        cur.execute(sql_text, params)
    conn.commit()
    affected = int(cur.rowcount or 0)
    conn.close()
    return affected


def fetch_one(sql_text, params=()):
    conn = get_connection()
    cur = conn.cursor()
    if DB_BACKEND == "postgres":
        cur.execute(_to_pg_sql(sql_text), params)
    else:
        cur.execute(sql_text, params)
    row = cur.fetchone()
    conn.close()
    return row


def fetch_all(sql_text, params=()):
    conn = get_connection()
    cur = conn.cursor()
    if DB_BACKEND == "postgres":
        cur.execute(_to_pg_sql(sql_text), params)
    else:
        cur.execute(sql_text, params)
    rows = cur.fetchall()
    cols = [c[0] for c in cur.description] if cur.description else []
    conn.close()
    return [dict(zip(cols, r)) for r in rows]
