import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import bcrypt
import pytest
import requests

pytestmark = pytest.mark.e2e

BASE_DIR = Path(__file__).resolve().parent
TEST_USER = "e2e_user"
TEST_PASS = "Secret123!"
ADMIN_USER = "admin"
ADMIN_PASS = "Admin@12345"


def _seed_test_user(db_path):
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
    cur.execute("DELETE FROM app_users WHERE username = ?", (TEST_USER,))
    cur.execute("DELETE FROM app_users WHERE username = ?", (ADMIN_USER,))
    cur.execute(
        """
        INSERT INTO app_users(username, password_hash, full_name, email, phone, role, is_active, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            TEST_USER,
            bcrypt.hashpw(TEST_PASS.encode("utf-8"), bcrypt.gensalt()).decode("utf-8"),
            "UI E2E User",
            "e2e@example.com",
            "1234567890",
            "Viewer",
            1,
            "2026-04-06 00:00:00",
        ),
    )
    cur.execute(
        """
        INSERT INTO app_users(username, password_hash, full_name, email, phone, role, is_active, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ADMIN_USER,
            bcrypt.hashpw(ADMIN_PASS.encode("utf-8"), bcrypt.gensalt()).decode("utf-8"),
            "E2E Admin",
            "admin@example.com",
            "9999999999",
            "Admin",
            1,
            "2026-04-06 00:00:00",
        ),
    )
    conn.commit()
    conn.close()


def _free_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    _, port = sock.getsockname()
    sock.close()
    return port


@pytest.fixture(scope="module")
def app_server(tmp_path_factory):
    if os.getenv("RUN_UI_E2E", "0") != "1":
        pytest.skip("Set RUN_UI_E2E=1 to execute browser E2E tests")

    temp_dir = tmp_path_factory.mktemp("ui_e2e")
    db_path = temp_dir / "events.db"
    log_path = temp_dir / "detection_log.txt"
    log_path.write_text("2026-04-06 11:00:00 -> INTRUSION DETECTED\n", encoding="utf-8")
    _seed_test_user(str(db_path))

    port = _free_port()
    env = os.environ.copy()
    env["APP_DB_PATH"] = str(db_path)
    env["APP_LOG_PATH"] = str(log_path)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(BASE_DIR / "app.py"),
        "--server.headless",
        "true",
        "--server.port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            output = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"Streamlit failed to start.\n{output}")
        try:
            resp = requests.get(url, timeout=1)
            if resp.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        proc.terminate()
        output = proc.stdout.read() if proc.stdout else ""
        raise TimeoutError(f"Streamlit did not become ready in time.\n{output}")

    yield url

    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def test_login_module_switch_and_pdf_download(app_server):
    playwright = pytest.importorskip("playwright.sync_api")

    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(app_server, wait_until="networkidle")

        page.get_by_role("button", name="Sign in").click()
        page.get_by_label("Username or Email").wait_for(timeout=15000)
        page.get_by_label("Username or Email").fill(TEST_USER)
        page.get_by_role("textbox", name="Password").fill(TEST_PASS)
        page.get_by_role("button", name="Login").click()

        page.get_by_text("System Health").wait_for(timeout=20000)
        page.get_by_label("Select Module").click()
        page.get_by_role("option", name=re.compile("Motion Detection", re.IGNORECASE)).click()
        page.get_by_text("Detection Analytics").wait_for(timeout=15000)

        with page.expect_download() as dl:
            page.get_by_role("button", name="Download Daily PDF Report").click()

        download = dl.value
        assert download.suggested_filename == "daily_security_report.pdf"
        browser.close()


def test_admin_center_tabs_and_event_filters(app_server):
    playwright = pytest.importorskip("playwright.sync_api")

    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(app_server, wait_until="networkidle")

        page.get_by_role("button", name="Sign in").click()
        page.get_by_label("Username or Email").wait_for(timeout=15000)
        page.get_by_label("Username or Email").fill(ADMIN_USER)
        page.get_by_role("textbox", name="Password").fill(ADMIN_PASS)
        page.get_by_role("button", name="Login").click()

        page.get_by_text("System Health").wait_for(timeout=20000)
        page.get_by_label("Select Module").click()
        page.get_by_role("option", name=re.compile("Admin Control", re.IGNORECASE)).click()
        page.get_by_text("Role & Permission Control").wait_for(timeout=20000)
        page.get_by_text("Security Control").wait_for(timeout=20000)

        page.get_by_label("Select Module").click()
        page.get_by_role("option", name=re.compile("Event Investigation", re.IGNORECASE)).click()
        page.get_by_text("Event Investigation Timeline").wait_for(timeout=20000)
        page.get_by_text("Timeline events:").wait_for(timeout=20000)

        browser.close()
