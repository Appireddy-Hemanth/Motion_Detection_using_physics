import sqlite3
from pathlib import Path


def _init_schema(db_path: Path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS app_users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            full_name TEXT,
            email TEXT,
            phone TEXT,
            role TEXT DEFAULT 'Viewer',
            is_active INTEGER DEFAULT 1,
            is_deleted INTEGER DEFAULT 0,
            deleted_at TEXT,
            deleted_by TEXT,
            twofa_secret TEXT,
            twofa_enabled INTEGER DEFAULT 0,
            failed_attempts INTEGER DEFAULT 0,
            lockout_until TEXT,
            last_login TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS role_permissions (
            role TEXT NOT NULL,
            module TEXT NOT NULL,
            can_access INTEGER DEFAULT 0,
            updated_at TEXT,
            PRIMARY KEY(role, module)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS event_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event TEXT NOT NULL,
            is_deleted INTEGER DEFAULT 0,
            deleted_at TEXT,
            deleted_by TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def test_admin_user_lifecycle_and_permission_matrix(tmp_path):
    db_path = tmp_path / "integration.db"
    _init_schema(db_path)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Create baseline Admin and Operator users.
    cur.execute(
        """
        INSERT INTO app_users(username, password_hash, role, is_active, is_deleted, created_at)
        VALUES ('admin', 'hash', 'Admin', 1, 0, '2026-04-07 00:00:00')
        """
    )
    cur.execute(
        """
        INSERT INTO app_users(username, password_hash, role, is_active, is_deleted, created_at)
        VALUES ('operator1', 'hash', 'Operator', 1, 0, '2026-04-07 00:00:00')
        """
    )

    # Role update workflow.
    cur.execute("UPDATE app_users SET role = 'Viewer' WHERE username = 'operator1'")
    cur.execute("SELECT role FROM app_users WHERE username = 'operator1'")
    assert cur.fetchone()[0] == "Viewer"

    # Deactivate and soft-delete workflow.
    cur.execute("UPDATE app_users SET is_active = 0 WHERE username = 'operator1'")
    cur.execute("UPDATE app_users SET is_deleted = 1, deleted_by = 'admin' WHERE username = 'operator1'")
    cur.execute("SELECT is_active, is_deleted, deleted_by FROM app_users WHERE username = 'operator1'")
    assert cur.fetchone() == (0, 1, "admin")

    # Restore workflow.
    cur.execute("UPDATE app_users SET is_deleted = 0, deleted_by = NULL WHERE username = 'operator1'")
    cur.execute("SELECT is_deleted FROM app_users WHERE username = 'operator1'")
    assert cur.fetchone()[0] == 0

    # Permission matrix workflow.
    cur.execute(
        """
        INSERT INTO role_permissions(role, module, can_access, updated_at)
        VALUES ('Viewer', 'Rules Engine', 0, '2026-04-07 00:00:00')
        """
    )
    cur.execute(
        """
        INSERT INTO role_permissions(role, module, can_access, updated_at)
        VALUES ('Operator', 'Rules Engine', 1, '2026-04-07 00:00:00')
        """
    )
    cur.execute("SELECT can_access FROM role_permissions WHERE role='Viewer' AND module='Rules Engine'")
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT can_access FROM role_permissions WHERE role='Operator' AND module='Rules Engine'")
    assert cur.fetchone()[0] == 1

    # Event soft-delete and restore workflow.
    cur.execute("INSERT INTO event_log(timestamp, event, is_deleted) VALUES ('2026-04-07 10:00:00', 'INTRUSION', 0)")
    event_id = cur.lastrowid
    cur.execute("UPDATE event_log SET is_deleted = 1, deleted_by = 'admin' WHERE id = ?", (event_id,))
    cur.execute("SELECT is_deleted, deleted_by FROM event_log WHERE id = ?", (event_id,))
    assert cur.fetchone() == (1, "admin")
    cur.execute("UPDATE event_log SET is_deleted = 0, deleted_by = NULL WHERE id = ?", (event_id,))
    cur.execute("SELECT is_deleted FROM event_log WHERE id = ?", (event_id,))
    assert cur.fetchone()[0] == 0

    conn.commit()
    conn.close()
