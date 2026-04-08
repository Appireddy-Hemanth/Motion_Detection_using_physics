"""One-time migration utility: SQLite -> PostgreSQL."""

import os
import sqlite3
import importlib
from pathlib import Path

SQLITE_DB = os.getenv("SQLITE_DB_PATH", str(Path(__file__).resolve().parent / "events.db"))
POSTGRES_DSN = os.getenv("POSTGRES_DSN", "")

TABLES = [
    "app_users",
    "event_log",
    "alert_rules",
    "audit_log",
    "system_settings",
    "role_permissions",
    "notification_log",
    "notification_queue",
    "password_reset_tokens",
]


def migrate_table(sqlite_conn, pg_conn, table_name):
    s_cur = sqlite_conn.cursor()
    p_cur = pg_conn.cursor()

    s_cur.execute(f"SELECT * FROM {table_name}")
    rows = s_cur.fetchall()
    columns = [d[0] for d in s_cur.description]

    if not rows:
        return 0

    placeholders = ",".join(["%s"] * len(columns))
    col_list = ",".join(columns)
    insert_sql = f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders}) ON CONFLICT DO NOTHING"

    p_cur.executemany(insert_sql, rows)
    pg_conn.commit()
    return len(rows)


def main():
    if not POSTGRES_DSN:
        raise RuntimeError("Set POSTGRES_DSN environment variable before running migration")

    if importlib.util.find_spec("psycopg2") is None:
        raise RuntimeError("psycopg2-binary package is required for PostgreSQL migration")

    import psycopg2  # type: ignore

    sqlite_conn = sqlite3.connect(SQLITE_DB)
    pg_conn = psycopg2.connect(POSTGRES_DSN)

    total = 0
    for table in TABLES:
        try:
            count = migrate_table(sqlite_conn, pg_conn, table)
            total += count
            print(f"Migrated {count} row(s) from {table}")
        except Exception as exc:
            print(f"Skipped {table}: {exc}")

    sqlite_conn.close()
    pg_conn.close()
    print(f"Migration complete. Total rows moved: {total}")


if __name__ == "__main__":
    main()
