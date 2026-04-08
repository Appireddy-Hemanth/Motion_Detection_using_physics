"""Streamlit dashboard for Smart Environment & Energy Monitor"""

import datetime
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import smtplib
import sqlite3
import time
import base64
from pathlib import Path
from email.message import EmailMessage

import bcrypt
import cv2
import pandas as pd
import requests
import streamlit as st
try:
    import redis
except Exception:  # pragma: no cover
    redis = None

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency fallback
    load_dotenv = None

import ai_assistant
from energy_prediction import (
    load_energy_data,
    predict_future,
    preprocess as preprocess_energy,
    train_model as train_energy_model,
)
from environment_monitor import (
    detect_anomalies,
    load_environment_data,
    preprocess as preprocess_environment,
    run_monitor,
)
from predictive_maintenance import (
    detect_failure,
    load_sensor_data,
    preprocess as preprocess_maintenance,
    train_model as train_maintenance_model,
)

st.set_page_config(page_title="AI Smart Monitoring", layout="wide")
st.title("AI Powered Smart Monitoring System for Motion, Environment & Energy")

BASE_DIR = Path(__file__).resolve().parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

LOG_PATH = os.getenv("APP_LOG_PATH", str(BASE_DIR / "detection_log.txt"))
DB_PATH = os.getenv("APP_DB_PATH", str(BASE_DIR / "events.db"))
APP_RUNTIME_LOG = os.getenv("APP_RUNTIME_LOG", str(BASE_DIR / "app_runtime.log"))

AUTH_MAX_ATTEMPTS = int(os.getenv("AUTH_MAX_ATTEMPTS", "5"))
AUTH_LOCKOUT_MINUTES = int(os.getenv("AUTH_LOCKOUT_MINUTES", "15"))
MOTION_INFERENCE_STEP_DEFAULT = int(os.getenv("MOTION_INFERENCE_STEP", "1"))
SESSION_TIMEOUT_MINUTES = int(os.getenv("SESSION_TIMEOUT_MINUTES", "30"))
AUTH_RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("AUTH_RATE_LIMIT_WINDOW_SECONDS", "60"))
AUTH_RATE_LIMIT_MAX_ATTEMPTS = int(os.getenv("AUTH_RATE_LIMIT_MAX_ATTEMPTS", "10"))
OTP_TIME_STEP_SECONDS = int(os.getenv("OTP_TIME_STEP_SECONDS", "30"))
OTP_DIGITS = int(os.getenv("OTP_DIGITS", "6"))
PASSWORD_RESET_TOKEN_TTL_MINUTES = int(os.getenv("PASSWORD_RESET_TOKEN_TTL_MINUTES", "30"))
NOTIFICATION_MAX_RETRIES = int(os.getenv("NOTIFICATION_MAX_RETRIES", "3"))
SQLITE_TIMEOUT_SECONDS = float(os.getenv("SQLITE_TIMEOUT_SECONDS", "30"))
SQLITE_BUSY_TIMEOUT_MS = int(os.getenv("SQLITE_BUSY_TIMEOUT_MS", "30000"))
AUTO_PROCESS_QUEUE_ON_STARTUP = os.getenv("AUTO_PROCESS_QUEUE_ON_STARTUP", "0") == "1"
STARTUP_QUEUE_MAX_ITEMS = int(os.getenv("STARTUP_QUEUE_MAX_ITEMS", "5"))
EVENT_QUERY_LIMIT = int(os.getenv("EVENT_QUERY_LIMIT", "1500"))
APP_SECRET_KEY = os.getenv("APP_SECRET_KEY", "dev-not-secure-change-me")
PRODUCTION_MODE = os.getenv("PRODUCTION_MODE", "0") == "1"
EVENT_RETENTION_DAYS = int(os.getenv("EVENT_RETENTION_DAYS", "90"))
MASK_PII_EXPORTS = os.getenv("MASK_PII_EXPORTS", "1") == "1"
REDIS_URL = os.getenv("REDIS_URL", "")

logging.basicConfig(
    filename=APP_RUNTIME_LOG,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("ai_smart_system")

MOTION_STATS = {"frames": 0, "total_ms": 0.0}
CAMERA_HEALTH = {}
CAMERA_HEATMAP = {}
LAST_PERSON_SEEN = {}
LAST_CROSS_CAMERA_EVENT = {}
RULE_TRIGGER_CACHE = {}
SNAPSHOT_DIR = BASE_DIR / "event_snapshots"
LOGIN_RATE_BUCKET = {}
BACKUP_DIR = BASE_DIR / "backups"
REDIS_CLIENT = None

if REDIS_URL and redis is not None:
    try:
        REDIS_CLIENT = redis.from_url(REDIS_URL, decode_responses=True)
        REDIS_CLIENT.ping()
    except Exception:
        REDIS_CLIENT = None


def _safe_json_dumps(payload):
    try:
        return json.dumps(payload, ensure_ascii=True)
    except Exception:
        return "{}"


def _db_connect(db_path=DB_PATH):
    conn = sqlite3.connect(db_path, timeout=SQLITE_TIMEOUT_SECONDS)
    conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    return conn


def _db_with_retry(operation, db_path=DB_PATH, retries=5):
    for attempt in range(max(1, int(retries))):
        conn = None
        try:
            conn = _db_connect(db_path)
            return operation(conn)
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() and attempt < retries - 1:
                time.sleep(0.15 * (attempt + 1))
                continue
            raise
        finally:
            if conn is not None:
                conn.close()


def _hash_token(raw_token):
    return hashlib.sha256(f"{APP_SECRET_KEY}:{raw_token}".encode("utf-8")).hexdigest()


def _generate_totp_secret():
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")


def _normalize_base32_secret(secret):
    s = (secret or "").strip().upper().replace(" ", "")
    pad = len(s) % 8
    if pad:
        s += "=" * (8 - pad)
    return s


def _totp_code(secret, at_ts=None, step=OTP_TIME_STEP_SECONDS, digits=OTP_DIGITS):
    if at_ts is None:
        at_ts = int(time.time())
    counter = int(at_ts // max(1, int(step)))
    key = base64.b32decode(_normalize_base32_secret(secret), casefold=True)
    msg = counter.to_bytes(8, "big")
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = int.from_bytes(digest[offset : offset + 4], "big") & 0x7FFFFFFF
    return str(code_int % (10**digits)).zfill(digits)


def _verify_totp_code(secret, code, skew_steps=1):
    value = (code or "").strip()
    if not value.isdigit():
        return False
    now = int(time.time())
    for drift in range(-int(skew_steps), int(skew_steps) + 1):
        if _totp_code(secret, at_ts=now + drift * OTP_TIME_STEP_SECONDS) == value:
            return True
    return False


def _check_login_rate_limit(login_id):
    key = (login_id or "").strip().lower() or "anonymous"
    if REDIS_CLIENT is not None:
        try:
            redis_key = f"auth:rl:{key}"
            current = int(REDIS_CLIENT.get(redis_key) or 0)
            if current >= AUTH_RATE_LIMIT_MAX_ATTEMPTS:
                ttl = int(REDIS_CLIENT.ttl(redis_key) or AUTH_RATE_LIMIT_WINDOW_SECONDS)
                return True, max(1, ttl)
            return False, 0
        except Exception:
            pass

    now = time.time()
    window_start = now - AUTH_RATE_LIMIT_WINDOW_SECONDS
    bucket = LOGIN_RATE_BUCKET.get(key, [])
    bucket = [ts for ts in bucket if ts >= window_start]
    LOGIN_RATE_BUCKET[key] = bucket
    if len(bucket) >= AUTH_RATE_LIMIT_MAX_ATTEMPTS:
        retry_after = int(max(1, AUTH_RATE_LIMIT_WINDOW_SECONDS - (now - bucket[0])))
        return True, retry_after
    return False, 0


def _register_login_attempt(login_id):
    key = (login_id or "").strip().lower() or "anonymous"
    if REDIS_CLIENT is not None:
        try:
            redis_key = f"auth:rl:{key}"
            pipe = REDIS_CLIENT.pipeline()
            pipe.incr(redis_key)
            pipe.expire(redis_key, AUTH_RATE_LIMIT_WINDOW_SECONDS)
            pipe.execute()
            return
        except Exception:
            pass

    now = time.time()
    LOGIN_RATE_BUCKET.setdefault(key, []).append(now)


def _clear_login_rate_limit(login_id):
    key = (login_id or "").strip().lower() or "anonymous"
    if REDIS_CLIENT is not None:
        try:
            REDIS_CLIENT.delete(f"auth:rl:{key}")
            return
        except Exception:
            pass

    if key in LOGIN_RATE_BUCKET:
        del LOGIN_RATE_BUCKET[key]


def _enqueue_notification(kind, channel, message, severity="Low", payload=None, db_path=DB_PATH):
    payload_text = _safe_json_dumps(payload or {})
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO notification_queue(
            created_at, kind, channel, message, severity,
            status, payload_json, retry_count, max_retries, next_retry_at
        ) VALUES (?, ?, ?, ?, ?, 'queued', ?, 0, ?, ?)
        """,
        (
            now_str,
            kind,
            channel,
            message,
            severity,
            payload_text,
            NOTIFICATION_MAX_RETRIES,
            now_str,
        ),
    )
    conn.commit()
    conn.close()


def _process_notification_queue(max_items=10, db_path=DB_PATH):
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, kind, channel, message, severity, payload_json, retry_count, max_retries
        FROM notification_queue
        WHERE status IN ('queued', 'retry') AND (next_retry_at IS NULL OR next_retry_at <= ?)
        ORDER BY id ASC
        LIMIT ?
        """,
        (now_str, int(max_items)),
    )
    rows = cur.fetchall()

    for row in rows:
        notif_id, kind, channel, message, severity, payload_json, retry_count, max_retries = row
        payload = {}
        try:
            payload = json.loads(payload_json or "{}")
        except Exception:
            payload = {}

        try:
            if channel == "email":
                _send_email_alert(
                    message,
                    payload.get("smtp_host", ""),
                    int(payload.get("smtp_port", 587)),
                    payload.get("smtp_sender", ""),
                    payload.get("smtp_password", ""),
                    payload.get("smtp_recipient", ""),
                )
            elif channel == "telegram":
                _send_telegram_alert(
                    message,
                    payload.get("telegram_token", ""),
                    payload.get("telegram_chat_id", ""),
                )

            cur.execute(
                "UPDATE notification_queue SET status = 'sent', last_error = NULL WHERE id = ?",
                (notif_id,),
            )
            _log_notification(kind, channel, message, severity, status="sent")
        except Exception as exc:
            retry_next = retry_count + 1
            if retry_next <= int(max_retries or NOTIFICATION_MAX_RETRIES):
                delay_seconds = 2 ** min(retry_next + 1, 6)
                next_at = (datetime.datetime.now() + datetime.timedelta(seconds=delay_seconds)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                cur.execute(
                    """
                    UPDATE notification_queue
                    SET status = 'retry', retry_count = ?, next_retry_at = ?, last_error = ?
                    WHERE id = ?
                    """,
                    (retry_next, next_at, str(exc)[:500], notif_id),
                )
                _log_notification(kind, channel, message, severity, status="retry", last_error=str(exc)[:200])
            else:
                cur.execute(
                    """
                    UPDATE notification_queue
                    SET status = 'failed', retry_count = ?, last_error = ?
                    WHERE id = ?
                    """,
                    (retry_next, str(exc)[:500], notif_id),
                )
                _log_notification(kind, channel, message, severity, status="failed", last_error=str(exc)[:200])

    conn.commit()
    conn.close()


def _backup_database(db_path=DB_PATH):
    src = Path(db_path)
    if not src.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = BACKUP_DIR / f"events_backup_{stamp}.db"
    dst.write_bytes(src.read_bytes())
    return str(dst)


def _restore_database(uploaded_bytes, db_path=DB_PATH):
    if not uploaded_bytes:
        return False, "No database payload provided"
    db_target = Path(db_path)
    _backup_database(db_path)
    db_target.write_bytes(uploaded_bytes)
    return True, "Database restored successfully"


def _mask_pii_value(value):
    text = str(value or "")
    if not text:
        return ""
    if "@" in text:
        head, _, tail = text.partition("@")
        return (head[:2] + "***@" + tail) if len(head) >= 2 else "***@" + tail
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) >= 7:
        return "***" + digits[-4:]
    if len(text) > 4:
        return text[:2] + "***"
    return "***"


def _mask_pii_dataframe(df):
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in ["email", "phone", "full_name", "person_name"]:
        if col in out.columns:
            out[col] = out[col].map(_mask_pii_value)
    return out


def _run_retention_policy(retention_days=EVENT_RETENTION_DAYS, actor="system", db_path=DB_PATH):
    cutoff = (datetime.datetime.now() - datetime.timedelta(days=int(retention_days))).strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE event_log
        SET is_deleted = 1, deleted_at = ?, deleted_by = ?
        WHERE COALESCE(is_deleted,0) = 0 AND timestamp < ?
        """,
        (
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            actor,
            cutoff,
        ),
    )
    affected = int(cur.rowcount or 0)
    conn.commit()
    conn.close()
    _record_audit_log(actor, "retention_run", "event_log", _safe_json_dumps({"retention_days": retention_days, "affected": affected}))
    return affected


def _build_totp_uri(username, secret, issuer="AI Smart System"):
    u = requests.utils.quote((username or "user").strip())
    iss = requests.utils.quote(issuer)
    return f"otpauth://totp/{iss}:{u}?secret={secret}&issuer={iss}&algorithm=SHA1&digits={OTP_DIGITS}&period={OTP_TIME_STEP_SECONDS}"


def _generate_qr_image(data_text):
    try:
        import qrcode
    except Exception:
        return None
    qr = qrcode.QRCode(version=1, box_size=6, border=2)
    qr.add_data(data_text)
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white")


def _get_observability_metrics(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    metrics = {}
    cur.execute("SELECT COUNT(*) FROM notification_queue WHERE status IN ('queued','retry')")
    metrics["queue_depth"] = int(cur.fetchone()[0] or 0)
    cur.execute("SELECT COUNT(*) FROM notification_queue WHERE status='failed'")
    metrics["failed_notifications"] = int(cur.fetchone()[0] or 0)
    cur.execute("SELECT COUNT(*) FROM audit_log WHERE action='login_failed' AND timestamp >= datetime('now','-1 day')")
    metrics["auth_fail_24h"] = int(cur.fetchone()[0] or 0)
    cur.execute("SELECT COUNT(*) FROM event_log WHERE event_type='intrusion' AND COALESCE(is_deleted,0)=0 AND timestamp >= datetime('now','-1 day')")
    metrics["intrusions_24h"] = int(cur.fetchone()[0] or 0)
    cur.execute("SELECT COUNT(*) FROM notification_queue WHERE status='retry'")
    metrics["notification_retries"] = int(cur.fetchone()[0] or 0)
    conn.close()

    now = time.time()
    active = [c for c, health in CAMERA_HEALTH.items() if now - health.get("last_seen", 0) < 8]
    avg_fps = 0.0
    if active:
        avg_fps = sum(float(CAMERA_HEALTH[c].get("fps", 0.0)) for c in active) / len(active)
    metrics["active_cameras"] = len(active)
    metrics["avg_camera_fps"] = round(avg_fps, 2)
    return metrics


def _is_night_hour(hour, night_start, night_end):
    if night_start <= night_end:
        return night_start <= hour < night_end
    return hour >= night_start or hour < night_end


def _classify_alert_severity(is_unknown, in_restricted_zone, is_night, event_type):
    if event_type == "cross_camera_tracking":
        return "Medium"
    if is_unknown and in_restricted_zone and is_night:
        return "Critical"
    if is_unknown and in_restricted_zone:
        return "High"
    if in_restricted_zone:
        return "Medium"
    return "Low"


def _allowed_modules_for_role(role):
    role = (role or "Viewer").strip().title()
    perms = _get_role_permissions_df()
    if perms.empty:
        if role == "Admin":
            return menu
        if role == "Operator":
            return [
                "Home",
                "Motion Detection",
                "Environmental Monitoring",
                "Real-Time Environment",
                "Energy Prediction",
                "Predictive Maintenance",
                "Event Investigation",
                "Rules Engine",
                "AI Assistant",
            ]
        return ["Home", "Real-Time Environment", "Event Investigation", "AI Assistant"]

    allowed = perms[(perms["role"] == role) & (perms["can_access"] == 1)]["module"].tolist()
    if role == "Admin" and "Admin Control Center" not in allowed:
        allowed.append("Admin Control Center")
    return allowed


def _get_users_df(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """
        SELECT username, full_name, email, phone, role, is_active, COALESCE(twofa_enabled,0) AS twofa_enabled, created_at, last_login
        FROM app_users
        WHERE COALESCE(is_deleted,0) = 0
        ORDER BY username ASC
        """,
        conn,
    )
    conn.close()
    return df


def _count_admin_users(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM app_users WHERE LOWER(role) = 'admin' AND COALESCE(is_deleted,0)=0 AND COALESCE(is_active,1)=1"
    )
    count = int(cur.fetchone()[0] or 0)
    conn.close()
    return count


def _record_audit_log(actor, action, target="", details="", db_path=DB_PATH):
    def _op(conn):
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO audit_log(timestamp, actor, action, target, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                (actor or "system").strip().lower(),
                action,
                target,
                details,
            ),
        )
        conn.commit()

    try:
        _db_with_retry(_op, db_path=db_path)
    except Exception:
        logger.exception("Audit log write failed for action=%s target=%s", action, target)


def _load_audit_logs(limit=300, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """
        SELECT timestamp, actor, action, target, details
        FROM audit_log
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        conn,
        params=(int(limit),),
    )
    conn.close()
    return df


def _log_notification(kind, channel, message, severity="Low", status="sent", last_error="", db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO notification_log(timestamp, kind, channel, message, severity, status, last_error)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            kind,
            channel,
            message,
            severity,
            status,
            last_error,
        ),
    )
    conn.commit()
    conn.close()


def _load_notification_logs(limit=300, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """
        SELECT timestamp, kind, channel, severity, status, message, last_error
        FROM notification_log
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        conn,
        params=(int(limit),),
    )
    conn.close()
    return df


def _get_setting(key, default_value="", db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT value FROM system_settings WHERE key = ?", (key,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        return default_value
    return row[0]


def _set_setting(key, value, actor="system", db_path=DB_PATH):
    prev_value = _get_setting(key, "", db_path=db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO system_settings(key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
        """,
        (key, str(value), datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()
    _record_audit_log(actor, "update_setting", key, _safe_json_dumps({"before": prev_value, "after": str(value)}))


def _module_setting_key(module_name):
    slug = re.sub(r"[^a-z0-9]+", "_", module_name.strip().lower()).strip("_")
    return f"feature_module_{slug}"


def _is_module_enabled(module_name):
    key = _module_setting_key(module_name)
    val = _get_setting(key, "1")
    return str(val).strip() != "0"


def _seed_role_permissions(db_path=DB_PATH):
    defaults = {
        "Admin": set(menu),
        "Operator": {
            "Home",
            "Motion Detection",
            "Event Investigation",
            "Rules Engine",
            "Environmental Monitoring",
            "Real-Time Environment",
            "Energy Prediction",
            "Predictive Maintenance",
            "AI Assistant",
        },
        "Viewer": {"Home", "Event Investigation", "Real-Time Environment", "AI Assistant"},
    }
    retries = 5
    for attempt in range(retries):
        conn = None
        try:
            conn = _db_connect(db_path)
            cur = conn.cursor()
            for role, modules in defaults.items():
                for module in menu:
                    cur.execute(
                        """
                        INSERT OR IGNORE INTO role_permissions(role, module, can_access, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            role,
                            module,
                            1 if module in modules else 0,
                            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        ),
                    )
            conn.commit()
            return
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() and attempt < retries - 1:
                time.sleep(0.2 * (attempt + 1))
                continue
            raise
        finally:
            if conn is not None:
                conn.close()


def _get_role_permissions_df(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT role, module, can_access, updated_at FROM role_permissions ORDER BY role, module",
        conn,
    )
    conn.close()
    return df


def _set_role_permission(role, module, can_access, actor="system", db_path=DB_PATH):
    prev_df = _get_role_permissions_df(db_path)
    prev_row = prev_df[(prev_df["role"] == role) & (prev_df["module"] == module)]
    prev_access = int(prev_row.iloc[0]["can_access"]) if not prev_row.empty else 0
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO role_permissions(role, module, can_access, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(role, module)
        DO UPDATE SET can_access = excluded.can_access, updated_at = excluded.updated_at
        """,
        (
            role,
            module,
            int(bool(can_access)),
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()
    _record_audit_log(
        actor,
        "update_permission",
        f"{role}:{module}",
        _safe_json_dumps({"before": prev_access, "after": int(bool(can_access))}),
    )


def _update_user_account(
    target_username,
    full_name,
    email,
    phone,
    role,
    is_active=None,
    twofa_enabled=None,
    new_password="",
    actor_username="",
    db_path=DB_PATH,
):
    username = (target_username or "").strip().lower()
    if not username:
        return False, "Target username is required"

    role = (role or "Viewer").strip().title()
    if role not in {"Viewer", "Operator", "Admin"}:
        return False, "Invalid role"

    full_name = (full_name or "").strip()
    email = (email or "").strip().lower()
    phone = (phone or "").strip()

    if email and not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return False, "Enter a valid email address"

    incoming_active = is_active
    incoming_twofa = twofa_enabled
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT username, role, is_active, COALESCE(twofa_enabled,0), COALESCE(twofa_secret,''), full_name, email, phone "
        "FROM app_users WHERE username = ? AND COALESCE(is_deleted,0)=0",
        (username,),
    )
    row = cur.fetchone()
    if row is None:
        conn.close()
        return False, "User not found"

    current_role = (row[1] or "Viewer").title()
    current_active = int(row[2] or 0)
    new_active = current_active if incoming_active is None else int(bool(incoming_active))
    current_twofa = int(row[3] or 0)
    current_twofa_secret = row[4] or ""
    new_twofa = current_twofa if incoming_twofa is None else int(bool(incoming_twofa))
    old_snapshot = {
        "full_name": row[5],
        "email": row[6],
        "phone": row[7],
        "role": current_role,
        "is_active": current_active,
        "twofa_enabled": current_twofa,
    }
    if current_role == "Admin" and role != "Admin" and _count_admin_users(db_path) <= 1:
        conn.close()
        return False, "Cannot downgrade the last Admin"
    if current_role == "Admin" and new_active == 0 and _count_admin_users(db_path) <= 1:
        conn.close()
        return False, "Cannot deactivate the last Admin"

    if email:
        cur.execute(
            "SELECT username FROM app_users WHERE email = ? AND username <> ? AND COALESCE(is_deleted,0)=0",
            (email, username),
        )
        if cur.fetchone() is not None:
            conn.close()
            return False, "Email is already used by another account"

    twofa_secret = current_twofa_secret
    if new_twofa == 1 and not twofa_secret:
        twofa_secret = _generate_totp_secret()

    if new_password:
        if len(new_password) < 6:
            conn.close()
            return False, "New password must be at least 6 characters"
        cur.execute(
            """
            UPDATE app_users
            SET full_name = ?, email = ?, phone = ?, role = ?, password_hash = ?, is_active = ?, twofa_enabled = ?, twofa_secret = ?
            WHERE username = ?
            """,
            (full_name, email, phone, role, _hash_password(new_password), new_active, new_twofa, twofa_secret, username),
        )
    else:
        cur.execute(
            """
            UPDATE app_users
            SET full_name = ?, email = ?, phone = ?, role = ?, is_active = ?, twofa_enabled = ?, twofa_secret = ?
            WHERE username = ?
            """,
            (full_name, email, phone, role, new_active, new_twofa, twofa_secret, username),
        )

    conn.commit()
    conn.close()
    new_snapshot = {
        "full_name": full_name,
        "email": email,
        "phone": phone,
        "role": role,
        "is_active": new_active,
        "twofa_enabled": new_twofa,
    }
    _record_audit_log(
        actor_username or "system",
        "update_user",
        username,
        _safe_json_dumps({"before": old_snapshot, "after": new_snapshot}),
    )

    if actor_username and actor_username.lower() == username:
        return True, "Your account was updated. Re-login is recommended if role changed."
    return True, "User updated successfully"


def _delete_user_account(target_username, actor_username, db_path=DB_PATH):
    target_username = (target_username or "").strip().lower()
    actor_username = (actor_username or "").strip().lower()
    if not target_username:
        return False, "Target username is required"

    if target_username == actor_username:
        return False, "Admin cannot delete the currently logged in account"

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT role, full_name, email FROM app_users WHERE username = ?", (target_username,))
    row = cur.fetchone()
    if row is None:
        conn.close()
        return False, "User not found"

    target_role = (row[0] or "Viewer").title()
    prev_snapshot = {"role": target_role, "full_name": row[1], "email": row[2]}
    if target_role == "Admin" and _count_admin_users(db_path) <= 1:
        conn.close()
        return False, "Cannot delete the last Admin account"

    cur.execute(
        """
        UPDATE app_users
        SET is_deleted = 1, deleted_at = ?, deleted_by = ?, is_active = 0
        WHERE username = ?
        """,
        (
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            actor_username,
            target_username,
        ),
    )
    conn.commit()
    conn.close()
    _record_audit_log(
        actor_username or "system",
        "delete_user",
        target_username,
        _safe_json_dumps({"before": prev_snapshot, "after": {"is_deleted": 1}}),
    )
    return True, "User soft-deleted successfully"


def _load_deleted_users_df(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """
        SELECT username, full_name, email, role, deleted_at, deleted_by
        FROM app_users
        WHERE COALESCE(is_deleted,0) = 1
        ORDER BY deleted_at DESC
        """,
        conn,
    )
    conn.close()
    return df


def _soft_delete_event(event_id, actor_username="system", db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT event, details FROM event_log WHERE id = ?", (int(event_id),))
    row = cur.fetchone()
    if row is None:
        conn.close()
        return False, "Event not found"
    cur.execute(
        "UPDATE event_log SET is_deleted = 1, deleted_at = ?, deleted_by = ? WHERE id = ?",
        (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), actor_username, int(event_id)),
    )
    conn.commit()
    conn.close()
    _record_audit_log(actor_username, "delete_event", str(event_id), _safe_json_dumps({"before": row[0], "after": "deleted"}))
    return True, "Event soft-deleted"


def _restore_event(event_id, actor_username="system", db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("UPDATE event_log SET is_deleted = 0, deleted_at = NULL, deleted_by = NULL WHERE id = ?", (int(event_id),))
    if cur.rowcount == 0:
        conn.close()
        return False, "Event not found"
    conn.commit()
    conn.close()
    _record_audit_log(actor_username, "restore_event", str(event_id), "restored")
    return True, "Event restored"


def _load_deleted_events_df(limit=500, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """
        SELECT id, timestamp, event, camera_id AS camera, severity, event_type, deleted_at, deleted_by
        FROM event_log
        WHERE COALESCE(is_deleted,0) = 1
        ORDER BY deleted_at DESC
        LIMIT ?
        """,
        conn,
        params=(int(limit),),
    )
    conn.close()
    return df


def _set_user_active(username, is_active, actor_username="", db_path=DB_PATH):
    username = (username or "").strip().lower()
    if not username:
        return False, "Username is required"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT role FROM app_users WHERE username = ?", (username,))
    row = cur.fetchone()
    if row is None:
        conn.close()
        return False, "User not found"
    role = (row[0] or "Viewer").title()
    if role == "Admin" and int(is_active) == 0 and _count_admin_users(db_path) <= 1:
        conn.close()
        return False, "Cannot deactivate the last Admin"

    cur.execute("UPDATE app_users SET is_active = ? WHERE username = ?", (int(bool(is_active)), username))
    conn.commit()
    conn.close()
    _record_audit_log(actor_username or "system", "set_user_active", username, f"is_active={int(bool(is_active))}")
    return True, "User activation status updated"


def _build_unified_signals(events_df):
    signals = {
        "alerts_today": 0,
        "active_cameras": 0,
        "avg_energy": None,
        "energy_trend": "Unavailable",
        "environment_status": "Unavailable",
        "ai_prediction": "N/A",
    }

    if events_df is not None and not events_df.empty:
        today = datetime.date.today()
        signals["alerts_today"] = int((events_df["date"] == today).sum())

    if CAMERA_HEALTH:
        now = time.time()
        online = [c for c, health in CAMERA_HEALTH.items() if now - health.get("last_seen", 0) < 8]
        signals["active_cameras"] = len(online)

    try:
        energy_df = load_energy_data(BASE_DIR / "datasets" / "energy.csv").dropna()
        energy_df = preprocess_energy(energy_df)
        if "energy_usage" in energy_df.columns and len(energy_df) > 4:
            recent = float(energy_df["energy_usage"].tail(6).mean())
            previous = float(energy_df["energy_usage"].head(len(energy_df) - 6).tail(6).mean())
            signals["avg_energy"] = recent
            signals["energy_trend"] = "Rising" if recent > previous else "Stable/Down"
            signals["ai_prediction"] = f"Next-hour baseline ~ {recent:.2f} kWh"
    except Exception:
        pass

    try:
        env_df = load_environment_data(BASE_DIR / "datasets" / "environment.csv").dropna()
        env_df = preprocess_environment(env_df)
        if not env_df.empty:
            latest = env_df.sort_values("timestamp").iloc[-1]
            temp = float(latest.get("temperature", 0))
            humidity = float(latest.get("humidity", 0))
            if temp > 40 or humidity > 85:
                signals["environment_status"] = "Warning"
            elif temp > 35 or humidity > 75:
                signals["environment_status"] = "Watch"
            else:
                signals["environment_status"] = "Normal"
    except Exception:
        pass

    return signals


def _safe_eval_rule(expression, context):
    safe_context = {k: float(v) if isinstance(v, (int, float)) else bool(v) for k, v in context.items()}
    safe_context["True"] = True
    safe_context["False"] = False
    try:
        return bool(eval(expression, {"__builtins__": {}}, safe_context))
    except Exception:
        return False


def _load_rules(db_path=DB_PATH):
    _init_event_db(db_path)
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """
        SELECT id, name, expression, severity, event_type, enabled, cooldown_seconds, created_at
        FROM alert_rules
        ORDER BY id DESC
        """,
        conn,
    )
    conn.close()
    return df


def _evaluate_custom_rules(context, camera_id=None, zone_id="rules", db_path=DB_PATH):
    rules_df = _load_rules(db_path)
    if rules_df.empty:
        return []

    triggered = []
    now = time.time()
    for _, rule in rules_df.iterrows():
        if int(rule.get("enabled", 0)) != 1:
            continue
        expression = str(rule.get("expression", "")).strip()
        if not expression:
            continue

        cache_key = f"{rule['id']}:{camera_id}:{zone_id}"
        cooldown = int(rule.get("cooldown_seconds", 300) or 300)
        last_ts = RULE_TRIGGER_CACHE.get(cache_key, 0)
        if now - last_ts < cooldown:
            continue

        if _safe_eval_rule(expression, context):
            RULE_TRIGGER_CACHE[cache_key] = now
            details = f"Rule '{rule['name']}' matched expression: {expression}"
            _record_event(
                event=f"RULE_{rule['event_type'].upper()}",
                camera_id=camera_id,
                details=details,
                severity=rule["severity"],
                event_type="rule_engine",
                zone_id=zone_id,
                rule_name=rule["name"],
                metadata_json=_safe_json_dumps(context),
            )
            triggered.append(
                {
                    "name": rule["name"],
                    "severity": rule["severity"],
                    "event_type": rule["event_type"],
                    "details": details,
                }
            )
    return triggered


def _inject_modern_dashboard_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

        :root {
            --brand-primary: #2563eb;
            --brand-primary-dark: #1d4ed8;
            --brand-ink: #0f172a;
            --brand-subtle: #64748b;
            --surface-1: rgba(255, 255, 255, 0.84);
            --surface-2: rgba(248, 250, 252, 0.95);
            --stroke-soft: rgba(148, 163, 184, 0.28);
            --shadow-soft: 0 16px 36px rgba(15, 23, 42, 0.10);
        }

        html, body, [class*="css"], [data-testid="stAppViewContainer"] {
            font-family: 'Manrope', sans-serif;
        }

        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 14% 18%, rgba(59, 130, 246, 0.24), transparent 44%),
                radial-gradient(circle at 82% 10%, rgba(6, 182, 212, 0.20), transparent 40%),
                radial-gradient(circle at 70% 84%, rgba(14, 165, 233, 0.14), transparent 46%),
                linear-gradient(130deg, #edf5ff 0%, #f8fbff 42%, #eff9ff 100%);
            background-size: 180% 180%;
            animation: appGradientShift 16s ease infinite;
        }

        [data-testid="stHeader"] {
            background: rgba(255, 255, 255, 0.66);
            border-bottom: 1px solid var(--stroke-soft);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            color: var(--brand-ink) !important;
        }

        [data-testid="stToolbar"] button,
        [data-testid="stToolbar"] svg {
            color: #1f2937 !important;
        }

        [data-testid="stAppViewContainer"] .main .block-container {
            background: rgba(255, 255, 255, 0.58);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 20px;
            box-shadow: 0 22px 55px rgba(15, 23, 42, 0.08);
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
        }

        [data-testid="stStatusWidget"] {
            color: #111827 !important;
        }

        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] h4,
        [data-testid="stAppViewContainer"] h5,
        [data-testid="stAppViewContainer"] h6,
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] li,
        [data-testid="stAppViewContainer"] .stMarkdown,
        [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"],
        [data-testid="stAppViewContainer"] [data-testid="stMetricValue"] {
            color: var(--brand-ink) !important;
        }

        @keyframes appGradientShift {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #111827 62%, #1e293b 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }

        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }

        .sidebar-brand {
            border-radius: 14px;
            background: linear-gradient(145deg, rgba(37, 99, 235, 0.26), rgba(59, 130, 246, 0.08));
            border: 1px solid rgba(96, 165, 250, 0.40);
            box-shadow: 0 12px 28px rgba(2, 6, 23, 0.35);
            padding: 12px 13px;
            margin-bottom: 12px;
        }

        .sidebar-brand-title {
            font-size: 1rem;
            font-weight: 800;
            color: #f8fafc;
            margin-bottom: 2px;
            letter-spacing: 0.2px;
        }

        .sidebar-brand-sub {
            font-size: 0.82rem;
            color: #bfdbfe;
        }

        .sidebar-role {
            margin-top: 4px;
            margin-bottom: 10px;
            display: inline-block;
            padding: 5px 10px;
            border-radius: 999px;
            background: rgba(37, 99, 235, 0.26);
            color: #dbeafe;
            border: 1px solid rgba(147, 197, 253, 0.35);
            font-size: 0.78rem;
            font-weight: 700;
        }

        [data-testid="stSidebar"] .stSelectbox > div > div,
        [data-testid="stSidebar"] .stTextInput > div > div,
        [data-testid="stSidebar"] .stNumberInput > div > div,
        [data-testid="stSidebar"] .stTextArea > div > div,
        [data-testid="stSidebar"] .stDateInput > div > div,
        [data-testid="stSidebar"] .stTimeInput > div > div {
            background: rgba(15, 23, 42, 0.42);
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.30);
            transition: all .2s ease;
        }

        [data-testid="stSidebar"] .stSelectbox > div > div:hover,
        [data-testid="stSidebar"] .stTextInput > div > div:hover,
        [data-testid="stSidebar"] .stNumberInput > div > div:hover,
        [data-testid="stSidebar"] .stTextArea > div > div:hover,
        [data-testid="stSidebar"] .stDateInput > div > div:hover,
        [data-testid="stSidebar"] .stTimeInput > div > div:hover {
            transform: translateY(-1px);
            box-shadow: 0 10px 24px rgba(2, 6, 23, 0.34);
            border-color: rgba(96, 165, 250, 0.55);
        }

        [data-testid="stSidebar"] [data-baseweb="input"],
        [data-testid="stSidebar"] [data-baseweb="base-input"],
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-baseweb="textarea"] {
            background: rgba(15, 23, 42, 0.46) !important;
            border-radius: 12px !important;
            border: 1px solid rgba(148, 163, 184, 0.32) !important;
        }

        [data-testid="stSidebar"] [data-baseweb="input"] input,
        [data-testid="stSidebar"] [data-baseweb="base-input"] input,
        [data-testid="stSidebar"] [data-baseweb="textarea"] textarea,
        [data-testid="stSidebar"] [data-baseweb="select"] span,
        [data-testid="stSidebar"] [data-baseweb="select"] div {
            color: #f8fafc !important;
            -webkit-text-fill-color: #f8fafc !important;
            font-weight: 600;
        }

        [data-testid="stSidebar"] input::placeholder,
        [data-testid="stSidebar"] textarea::placeholder {
            color: #cbd5e1 !important;
            opacity: 1 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="input"] button,
        [data-testid="stSidebar"] [data-baseweb="base-input"] button {
            color: #cbd5e1 !important;
            background: transparent !important;
        }

        [data-testid="stSidebar"] [data-baseweb="input"]:focus-within,
        [data-testid="stSidebar"] [data-baseweb="base-input"]:focus-within,
        [data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within,
        [data-testid="stSidebar"] [data-baseweb="textarea"]:focus-within {
            border-color: rgba(125, 211, 252, 0.85) !important;
            box-shadow: 0 0 0 1px rgba(125, 211, 252, 0.45), 0 8px 18px rgba(2, 6, 23, 0.35) !important;
        }

        [data-testid="stSidebar"] .stSlider label,
        [data-testid="stSidebar"] .stCheckbox label,
        [data-testid="stSidebar"] .stMarkdown,
        [data-testid="stSidebar"] p {
            color: #dbeafe !important;
        }

        [data-testid="stSidebar"] [data-baseweb="checkbox"] > div {
            border-radius: 8px !important;
            border-color: rgba(148, 163, 184, 0.58) !important;
            background: rgba(15, 23, 42, 0.46) !important;
        }

        [data-testid="stSidebar"] [data-baseweb="checkbox"] svg {
            color: #bfdbfe !important;
            fill: #bfdbfe !important;
        }

        [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] [role="slider"] {
            background: #60a5fa !important;
            border: 2px solid #1e3a8a !important;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.45) !important;
        }

        [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] > div > div {
            background: linear-gradient(90deg, #2563eb, #38bdf8) !important;
        }

        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #bfdbfe !important;
        }

        /* Remove BaseWeb select indicator separator line in sidebar dropdowns. */
        [data-testid="stSidebar"] [data-baseweb="select"] > div > div:last-child,
        [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"] > div:last-child {
            border-left: none !important;
            box-shadow: none !important;
        }

        .dashboard-shell {
            animation: dashboardFade .35s ease;
        }

        @keyframes dashboardFade {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .top-header {
            border-radius: 18px;
            background: linear-gradient(165deg, rgba(255, 255, 255, 0.92), rgba(241, 245, 249, 0.84));
            border: 1px solid var(--stroke-soft);
            box-shadow: var(--shadow-soft);
            padding: 14px 18px;
            margin-bottom: 14px;
        }

        .top-header .meta {
            color: #64748b;
            font-size: 0.92rem;
        }

        .module-header {
            border-radius: 14px;
            background: linear-gradient(140deg, rgba(239, 246, 255, 0.98), rgba(255, 255, 255, 0.92));
            border: 1px solid rgba(147, 197, 253, 0.36);
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
            padding: 14px 16px;
            margin-bottom: 12px;
        }

        .module-title {
            font-size: 1.3rem;
            font-weight: 700;
            color: var(--brand-ink);
            margin-bottom: 2px;
        }

        .module-sub {
            font-size: 0.95rem;
            color: var(--brand-subtle);
        }

        .avatar-stack {
            display: flex;
            align-items: center;
            gap: 8px;
            justify-content: flex-end;
        }

        .avatar-chip {
            width: 34px;
            height: 34px;
            border-radius: 999px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            color: #fff;
            box-shadow: 0 8px 18px rgba(15, 23, 42, .2);
        }

        .avatar-a { background: linear-gradient(140deg, #6366f1, #8b5cf6); }
        .avatar-b { background: linear-gradient(140deg, #0ea5e9, #14b8a6); }
        .avatar-c { background: linear-gradient(140deg, #f97316, #fb7185); }

        .glass-card {
            border-radius: 18px;
            background: var(--surface-1);
            border: 1px solid var(--stroke-soft);
            box-shadow: var(--shadow-soft);
            padding: 16px;
            transition: transform .2s ease, box-shadow .2s ease;
        }

        .glass-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 18px 40px rgba(15, 23, 42, 0.14);
        }

        .metric-title {
            color: #475569;
            font-size: .9rem;
            margin-bottom: 6px;
        }

        .metric-value {
            font-size: 2rem;
            font-weight: 800;
            color: var(--brand-ink);
            line-height: 1;
        }

        .task-card {
            border-radius: 16px;
            background: #ffffff;
            border: 1px solid #e5e7eb;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
            padding: 14px;
        }

        [data-testid="stMetric"] {
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.26);
            background: rgba(255, 255, 255, 0.78);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
            padding: 10px 12px;
        }

        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"] {
            color: var(--brand-ink) !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(255, 255, 255, 0.78);
            border-radius: 12px;
            padding: 8px;
            border: 1px solid rgba(148, 163, 184, 0.24);
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 8px 12px !important;
            color: #334155 !important;
            font-weight: 700 !important;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
            color: #ffffff !important;
        }

        .stDataFrame,
        [data-testid="stTable"],
        [data-testid="stDataEditor"] {
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.26);
            overflow: hidden;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.07);
            background: rgba(255, 255, 255, 0.88);
        }

        .stAlert {
            border-radius: 12px;
            border-width: 1px !important;
        }

        [data-testid="stForm"] {
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: rgba(255, 255, 255, 0.84);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.07);
            padding: 12px;
        }

        .task-table {
            width: 100%;
            border-collapse: collapse;
            overflow: hidden;
            border-radius: 12px;
        }

        .task-table th {
            text-align: left;
            padding: 10px 12px;
            font-size: 0.9rem;
            color: #475569;
            border-bottom: 1px solid #e5e7eb;
            background: #f8fafc;
        }

        .task-table td {
            padding: 10px 12px;
            border-bottom: 1px solid #f1f5f9;
            color: #1f2937;
            font-size: 0.94rem;
        }

        .task-table tr:hover td {
            background: #f8fafc;
        }

        .badge {
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            display: inline-block;
        }

        .badge-high {
            color: #991b1b;
            background: #fee2e2;
        }

        .badge-medium {
            color: #854d0e;
            background: #fef3c7;
        }

        .badge-low {
            color: #065f46;
            background: #d1fae5;
        }

        .stButton > button, .stForm button {
            background: #ffffff !important;
            color: var(--brand-ink) !important;
            border-radius: 12px;
            border: 1px solid rgba(37, 99, 235, 0.28);
            transition: transform .18s ease, box-shadow .18s ease;
            font-weight: 700;
        }

        .stButton > button:hover, .stForm button:hover {
            transform: scale(1.02);
            box-shadow: 0 12px 24px rgba(37, 99, 235, 0.24);
        }

        .stButton > button[kind="primary"], .stForm button[kind="primary"] {
            background: linear-gradient(135deg, var(--brand-primary), var(--brand-primary-dark)) !important;
            color: #ffffff !important;
            border: 1px solid rgba(29, 78, 216, 0.52) !important;
        }

        .stButton > button[kind="secondary"], .stForm button[kind="secondary"] {
            background: #ffffff !important;
            color: #111827 !important;
            border: 1px solid rgba(99, 102, 241, 0.28) !important;
        }

        .stButton > button:disabled, .stForm button:disabled {
            opacity: 0.6;
            color: #64748b !important;
        }

        div[data-testid="InputInstructions"] {
            display: none !important;
        }

        .auth-title {
            text-align: center;
            font-size: 44px;
            font-weight: 800;
            margin-top: 8px;
            margin-bottom: 2px;
            color: #111827;
        }

        .auth-subtitle {
            text-align: center;
            font-size: 18px;
            color: #64748b;
            margin-bottom: 16px;
        }

        .auth-shell {
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.60);
            border: 1px solid rgba(148, 163, 184, 0.25);
            box-shadow: 0 18px 34px rgba(15, 23, 42, 0.10);
            padding: 14px;
            margin-top: 6px;
        }

        .auth-mode-title {
            font-size: 1.25rem;
            font-weight: 800;
            color: #0f172a;
            margin: 4px 0 2px 0;
        }

        .auth-mode-sub {
            color: #64748b;
            font-size: 0.93rem;
            margin-bottom: 8px;
        }

        .auth-side-panel {
            border-radius: 16px;
            background: linear-gradient(165deg, rgba(30, 64, 175, 0.95), rgba(30, 58, 138, 0.90));
            border: 1px solid rgba(96, 165, 250, 0.40);
            box-shadow: 0 16px 30px rgba(30, 64, 175, 0.22);
            padding: 16px;
            min-height: 100%;
        }

        .auth-side-title {
            color: #dbeafe;
            font-size: 1.02rem;
            font-weight: 800;
            margin-bottom: 10px;
        }

        .auth-side-item {
            color: #bfdbfe;
            font-size: 0.93rem;
            margin-bottom: 7px;
            line-height: 1.4;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 16px;
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(255, 255, 255, 0.9);
            box-shadow: 0 18px 34px rgba(15, 23, 42, 0.12);
        }

        .forgot-link {
            font-size: 0.95rem;
            margin-top: 2px;
            color: #2563eb;
        }

        .pulse-dot {
            width: 9px;
            height: 9px;
            border-radius: 999px;
            background: #22c55e;
            display: inline-block;
            box-shadow: 0 0 0 rgba(34,197,94,.7);
            animation: pulseAnim 1.8s infinite;
            margin-right: 8px;
        }

        @keyframes pulseAnim {
            0% { box-shadow: 0 0 0 0 rgba(34,197,94,.6); }
            70% { box-shadow: 0 0 0 10px rgba(34,197,94,0); }
            100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); }
        }

        @media (max-width: 992px) {
            [data-testid="stAppViewContainer"] .main .block-container {
                border-radius: 14px;
                padding-top: 1rem;
                padding-bottom: 1rem;
            }

            .top-header,
            .module-header,
            .glass-card,
            .task-card {
                border-radius: 12px;
            }

            .metric-value {
                font-size: 1.5rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_task_management_table():
    task_rows = [
        ("Prepare weekly intrusion report", "Security Ops", "High", "In Progress"),
        ("Review anomaly alerts", "Environment", "Medium", "Pending"),
        ("Re-train energy forecast model", "Energy Team", "Low", "Completed"),
        ("Validate camera stream health", "Infra", "High", "In Progress"),
    ]

    def badge_html(priority):
        klass = {
            "High": "badge badge-high",
            "Medium": "badge badge-medium",
            "Low": "badge badge-low",
        }.get(priority, "badge")
        return f"<span class='{klass}'>{priority}</span>"

    rows_html = "".join(
        [
            f"<tr><td>{name}</td><td>{owner}</td><td>{badge_html(priority)}</td><td>{status}</td></tr>"
            for name, owner, priority, status in task_rows
        ]
    )

    st.markdown(
        f"""
        <div class="task-card">
            <h4 style="margin:0 0 10px 0; color:#111827;">Task Management</h4>
            <table class="task-table">
                <thead>
                    <tr>
                        <th>Task</th>
                        <th>Owner</th>
                        <th>Priority</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_module_header(title, subtitle):
    st.markdown(
        f"""
        <div class="module-header">
            <div class="module-title">{title}</div>
            <div class="module-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


_inject_modern_dashboard_css()


def _hash_password(password):
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def _verify_password(password, stored_hash):
    if not stored_hash:
        return False, False

    # Legacy users were stored with plain SHA256 hex hashes. Support login and
    # migrate them to bcrypt on successful auth.
    if stored_hash.startswith("$2a$") or stored_hash.startswith("$2b$") or stored_hash.startswith("$2y$"):
        try:
            valid = bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
            return valid, False
        except Exception:
            return False, False

    import hashlib

    legacy_valid = hashlib.sha256(password.encode("utf-8")).hexdigest() == stored_hash
    return legacy_valid, legacy_valid


def _init_user_db(db_path=DB_PATH):
    conn = _db_connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA synchronous=NORMAL")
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

    # Lightweight migration for older databases created before profile fields
    # were introduced.
    cur.execute("PRAGMA table_info(app_users)")
    columns = {row[1] for row in cur.fetchall()}
    if "full_name" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN full_name TEXT")
    if "email" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN email TEXT")
    if "phone" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN phone TEXT")
    if "role" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN role TEXT DEFAULT 'Viewer'")
    if "is_active" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN is_active INTEGER DEFAULT 1")
    if "is_deleted" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN is_deleted INTEGER DEFAULT 0")
    if "deleted_at" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN deleted_at TEXT")
    if "deleted_by" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN deleted_by TEXT")
    if "twofa_secret" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN twofa_secret TEXT")
    if "twofa_enabled" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN twofa_enabled INTEGER DEFAULT 0")
    if "failed_attempts" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN failed_attempts INTEGER DEFAULT 0")
    if "lockout_until" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN lockout_until TEXT")
    if "last_login" not in columns:
        cur.execute("ALTER TABLE app_users ADD COLUMN last_login TEXT")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            actor TEXT,
            action TEXT NOT NULL,
            target TEXT,
            details TEXT
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS system_settings (
            key TEXT PRIMARY KEY,
            value TEXT,
            updated_at TEXT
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
        CREATE TABLE IF NOT EXISTS notification_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            kind TEXT,
            channel TEXT,
            message TEXT,
            severity TEXT,
            status TEXT DEFAULT 'sent',
            last_error TEXT
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS notification_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            kind TEXT,
            channel TEXT,
            message TEXT,
            severity TEXT,
            status TEXT DEFAULT 'queued',
            payload_json TEXT,
            retry_count INTEGER DEFAULT 0,
            max_retries INTEGER DEFAULT 3,
            next_retry_at TEXT,
            last_error TEXT
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS password_reset_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            token_hash TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            used_at TEXT
        )
        """
    )

    cur.execute("PRAGMA table_info(notification_log)")
    noti_cols = {row[1] for row in cur.fetchall()}
    if "status" not in noti_cols:
        cur.execute("ALTER TABLE notification_log ADD COLUMN status TEXT DEFAULT 'sent'")
    if "last_error" not in noti_cols:
        cur.execute("ALTER TABLE notification_log ADD COLUMN last_error TEXT")

    conn.commit()
    conn.close()


def _register_user(username, password, full_name, email, phone, role="Viewer", db_path=DB_PATH):
    username = username.strip().lower()
    full_name = full_name.strip()
    email = email.strip().lower()
    phone = phone.strip()

    if not username:
        return False, "Username is required"
    if not full_name:
        return False, "Full name is required"
    if not email:
        return False, "Email is required"
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return False, "Enter a valid email address"
    phone_digits = "".join(ch for ch in phone if ch.isdigit())
    if len(phone_digits) < 7:
        return False, "Enter a valid phone number"
    if len(password) < 6:
        return False, "Password must be at least 6 characters"
    role = (role or "Viewer").strip().title()
    if role not in {"Viewer", "Operator", "Admin"}:
        role = "Viewer"

    def _op(conn):
        cur = conn.cursor()
        cur.execute("SELECT username FROM app_users WHERE username = ?", (username,))
        if cur.fetchone() is not None:
            return "exists", None

        cur.execute("SELECT username FROM app_users WHERE email = ? AND COALESCE(is_deleted,0) = 0", (email,))
        if cur.fetchone() is not None:
            return "email_exists", None

        cur.execute("SELECT COUNT(*) FROM app_users WHERE LOWER(role) = 'admin' AND COALESCE(is_deleted,0) = 0")
        admin_count = int(cur.fetchone()[0] or 0)
        assigned_role = "Admin" if admin_count == 0 else role

        cur.execute(
            """
            INSERT INTO app_users(username, password_hash, full_name, email, phone, role, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                username,
                _hash_password(password),
                full_name,
                email,
                phone,
                assigned_role,
                1,
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()
        return "ok", assigned_role

    try:
        status, assigned_role = _db_with_retry(_op, db_path=db_path)
    except sqlite3.OperationalError:
        return False, "Database is busy. Please try again."

    if status == "exists":
        return False, "Username already exists"
    if status == "email_exists":
        return False, "Email already registered"

    _record_audit_log("system", "register_user", username, f"role={assigned_role}")
    if assigned_role == "Admin":
        return True, "Registration successful. This first account was assigned Admin role."
    return True, "Registration successful. Please login."


def _authenticate_user(login_id, password, db_path=DB_PATH):
    login_id = login_id.strip().lower()
    if not login_id or not password:
        return False, "", None, "Username/Email and password are required"

    limited, retry_after = _check_login_rate_limit(login_id)
    if limited:
        return False, "", None, f"Too many attempts. Wait about {retry_after} second(s)."

    def _fetch_user(conn):
        cur = conn.cursor()
        cur.execute(
            """
             SELECT username, password_hash, full_name, email, phone, role, is_active, failed_attempts, lockout_until,
                 COALESCE(is_deleted,0), COALESCE(twofa_enabled,0), twofa_secret
            FROM app_users
             WHERE (username = ? OR email = ?) AND COALESCE(is_deleted,0) = 0
            """,
            (login_id, login_id),
        )
        return cur.fetchone()

    try:
        row = _db_with_retry(_fetch_user, db_path=db_path)
    except sqlite3.OperationalError:
        return False, "", None, "Database is busy. Please try again."

    if row is None:
        return False, "", None, "Invalid username/email or password"

    username = row[0]
    stored_hash = row[1]
    is_active = int(row[6] or 0)
    failed_attempts = row[7] or 0
    lockout_until_raw = row[8]
    is_deleted = int(row[9] or 0)
    twofa_enabled = int(row[10] or 0)
    twofa_secret = row[11] or ""

    if is_deleted == 1:
        return False, "", None, "Account is deleted. Contact Admin."

    if is_active != 1:
        return False, "", None, "Account is deactivated. Contact Admin."

    if lockout_until_raw:
        try:
            lockout_until = datetime.datetime.fromisoformat(lockout_until_raw)
            if datetime.datetime.now() < lockout_until:
                remaining = int((lockout_until - datetime.datetime.now()).total_seconds() // 60) + 1
                return False, "", None, f"Account is temporarily locked. Try again in about {remaining} minute(s)."
        except Exception:
            pass

    valid, needs_rehash = _verify_password(password, stored_hash)
    profile = {
        "full_name": row[2] or username,
        "email": row[3] or "",
        "phone": row[4] or "",
        "role": (row[5] or "Viewer").title(),
        "twofa_enabled": twofa_enabled,
        "twofa_secret": twofa_secret,
    }
    if not valid:
        _register_login_attempt(login_id)
        failed_attempts += 1
        lockout_value = None
        if failed_attempts >= AUTH_MAX_ATTEMPTS:
            lockout_value = (datetime.datetime.now() + datetime.timedelta(minutes=AUTH_LOCKOUT_MINUTES)).isoformat()
            failed_attempts = 0

        def _save_failed(conn):
            cur = conn.cursor()
            cur.execute(
                "UPDATE app_users SET failed_attempts = ?, lockout_until = ? WHERE username = ?",
                (failed_attempts, lockout_value, username),
            )
            conn.commit()

        try:
            _db_with_retry(_save_failed, db_path=db_path)
        except sqlite3.OperationalError:
            return False, "", None, "Database is busy. Please try again."

        _record_audit_log(username, "login_failed", username, "invalid credentials")
        return False, "", None, "Invalid username/email or password"

    def _save_success(conn):
        cur = conn.cursor()
        if needs_rehash:
            cur.execute(
                """
                UPDATE app_users
                SET password_hash = ?, failed_attempts = 0, lockout_until = NULL, last_login = ?
                WHERE username = ?
                """,
                (_hash_password(password), datetime.datetime.now().isoformat(), username),
            )
            logger.info("Migrated legacy password hash to bcrypt for user=%s", username)
        else:
            cur.execute(
                "UPDATE app_users SET failed_attempts = 0, lockout_until = NULL, last_login = ? WHERE username = ?",
                (datetime.datetime.now().isoformat(), username),
            )
        conn.commit()

    try:
        _db_with_retry(_save_success, db_path=db_path)
    except sqlite3.OperationalError:
        return False, "", None, "Database is busy. Please try again."

    _clear_login_rate_limit(login_id)
    _record_audit_log(username, "login_success", username, "authenticated")

    return True, username, profile, ""


def _init_event_db(db_path=DB_PATH):
    conn = _db_connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA synchronous=NORMAL")
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS event_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event TEXT NOT NULL,
            camera_id INTEGER,
            details TEXT,
            severity TEXT DEFAULT 'Low',
            event_type TEXT DEFAULT 'generic',
            zone_id TEXT,
            person_name TEXT,
            person_id TEXT,
            snapshot_path TEXT,
            rule_name TEXT,
            metadata_json TEXT,
            is_deleted INTEGER DEFAULT 0,
            deleted_at TEXT,
            deleted_by TEXT
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS alert_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            expression TEXT NOT NULL,
            severity TEXT NOT NULL,
            event_type TEXT NOT NULL,
            enabled INTEGER DEFAULT 1,
            cooldown_seconds INTEGER DEFAULT 300,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute("PRAGMA table_info(event_log)")
    columns = {row[1] for row in cur.fetchall()}
    if "severity" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN severity TEXT DEFAULT 'Low'")
    if "event_type" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN event_type TEXT DEFAULT 'generic'")
    if "zone_id" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN zone_id TEXT")
    if "person_name" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN person_name TEXT")
    if "person_id" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN person_id TEXT")
    if "snapshot_path" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN snapshot_path TEXT")
    if "rule_name" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN rule_name TEXT")
    if "metadata_json" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN metadata_json TEXT")
    if "is_deleted" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN is_deleted INTEGER DEFAULT 0")
    if "deleted_at" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN deleted_at TEXT")
    if "deleted_by" not in columns:
        cur.execute("ALTER TABLE event_log ADD COLUMN deleted_by TEXT")

    cur.execute("SELECT COUNT(*) FROM alert_rules")
    has_rules = int(cur.fetchone()[0] or 0)
    if has_rules == 0:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur.executemany(
            """
            INSERT INTO alert_rules(name, expression, severity, event_type, enabled, cooldown_seconds, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("Motion + no_face", "motion_detected and no_face_detected", "High", "security", 1, 120, now),
                ("High temperature", "temperature > 40", "Medium", "environment", 1, 300, now),
                ("Energy spike", "energy_spike", "Medium", "energy", 1, 300, now),
            ],
        )

    cur.execute("CREATE INDEX IF NOT EXISTS idx_event_log_timestamp ON event_log(timestamp)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_event_log_severity ON event_log(severity)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_event_log_camera ON event_log(camera_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_event_log_deleted ON event_log(is_deleted)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_notification_queue_status ON notification_queue(status, next_retry_at)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_password_reset_token_hash ON password_reset_tokens(token_hash)")

    conn.commit()
    conn.close()


def _create_password_reset_token(login_id, db_path=DB_PATH):
    login_id = (login_id or "").strip().lower()
    if not login_id:
        return False, "Account identifier required", ""

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT username, email FROM app_users WHERE (username = ? OR email = ?) AND COALESCE(is_deleted,0)=0",
        (login_id, login_id),
    )
    row = cur.fetchone()
    if row is None:
        conn.close()
        return False, "If account exists, a token was generated.", ""

    username, email = row[0], row[1]
    token = secrets.token_urlsafe(24)
    token_hash = _hash_token(token)
    now = datetime.datetime.now()
    exp = now + datetime.timedelta(minutes=PASSWORD_RESET_TOKEN_TTL_MINUTES)
    cur.execute(
        """
        INSERT INTO password_reset_tokens(username, token_hash, expires_at, created_at, used_at)
        VALUES (?, ?, ?, ?, NULL)
        """,
        (
            username,
            token_hash,
            exp.strftime("%Y-%m-%d %H:%M:%S"),
            now.strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()
    _record_audit_log(username, "password_reset_requested", username, "token generated")
    return True, f"Reset token generated for {email}", token


def _reset_password_with_token(token, new_password, db_path=DB_PATH):
    if not token or len(new_password or "") < 6:
        return False, "Invalid token or password too short"

    token_hash = _hash_token(token)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, username, expires_at, used_at
        FROM password_reset_tokens
        WHERE token_hash = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (token_hash,),
    )
    row = cur.fetchone()
    if row is None:
        conn.close()
        return False, "Invalid or expired token"

    token_id, username, expires_at, used_at = row
    if used_at:
        conn.close()
        return False, "Token already used"
    if datetime.datetime.fromisoformat(expires_at) < datetime.datetime.now():
        conn.close()
        return False, "Token expired"

    cur.execute(
        "UPDATE app_users SET password_hash = ?, failed_attempts = 0, lockout_until = NULL WHERE username = ?",
        (_hash_password(new_password), username),
    )
    cur.execute(
        "UPDATE password_reset_tokens SET used_at = ? WHERE id = ?",
        (now, token_id),
    )
    conn.commit()
    conn.close()
    _record_audit_log(username, "password_reset_completed", username, "password updated via token")
    return True, "Password reset successful"


def _restore_user_account(target_username, actor_username="system", db_path=DB_PATH):
    target_username = (target_username or "").strip().lower()
    if not target_username:
        return False, "Username required"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "UPDATE app_users SET is_deleted = 0, deleted_at = NULL, deleted_by = NULL WHERE username = ?",
        (target_username,),
    )
    if cur.rowcount == 0:
        conn.close()
        return False, "User not found"
    conn.commit()
    conn.close()
    _record_audit_log(actor_username, "restore_user", target_username, "restored soft-deleted account")
    return True, "User restored"


def _ensure_user_2fa_secret(username, db_path=DB_PATH):
    username = (username or "").strip().lower()
    if not username:
        return ""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT twofa_secret FROM app_users WHERE username = ?", (username,))
    row = cur.fetchone()
    existing = (row[0] or "") if row else ""
    if existing:
        conn.close()
        return existing

    secret = _generate_totp_secret()
    cur.execute("UPDATE app_users SET twofa_secret = ? WHERE username = ?", (secret, username))
    conn.commit()
    conn.close()
    return secret


def _is_2fa_required(profile):
    if not profile:
        return False
    role = (profile.get("role") or "Viewer").title()
    if role == "Admin" and _get_setting("security_admin_2fa_enabled", "0") == "1":
        return True
    return int(profile.get("twofa_enabled", 0) or 0) == 1


def _record_event(
    event,
    camera_id=None,
    details="",
    severity="Low",
    event_type="generic",
    zone_id="",
    person_name="",
    person_id="",
    snapshot_path="",
    rule_name="",
    metadata_json="",
    db_path=DB_PATH,
    log_path=LOG_PATH,
):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO event_log(
            timestamp, event, camera_id, details, severity, event_type,
            zone_id, person_name, person_id, snapshot_path, rule_name, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            timestamp,
            event,
            camera_id,
            details,
            severity,
            event_type,
            zone_id,
            person_name,
            person_id,
            snapshot_path,
            rule_name,
            metadata_json,
        ),
    )
    conn.commit()
    conn.close()
    logger.info("Event recorded: event=%s camera=%s severity=%s details=%s", event, camera_id, severity, details)

    # Keep legacy text log for compatibility with existing project files.
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            cam = f" [Cam {camera_id}]" if camera_id is not None else ""
            f.write(f"{timestamp} -> [{severity}] {event}{cam} {details}".strip() + "\n")
    except Exception:
        logger.exception("Failed writing legacy text event log")


def _save_rule(name, expression, severity, event_type, cooldown_seconds=300, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO alert_rules(name, expression, severity, event_type, enabled, cooldown_seconds, created_at)
        VALUES (?, ?, ?, ?, 1, ?, ?)
        """,
        (
            name.strip(),
            expression.strip(),
            severity.strip().title(),
            event_type.strip().lower(),
            int(cooldown_seconds),
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()
    _record_audit_log(
        "system",
        "create_rule",
        name.strip(),
        _safe_json_dumps(
            {
                "expression": expression.strip(),
                "severity": severity.strip().title(),
                "event_type": event_type.strip().lower(),
                "cooldown_seconds": int(cooldown_seconds),
            }
        ),
    )


def _send_email_alert(message, smtp_host, smtp_port, sender, password, recipient):
    email = EmailMessage()
    email["Subject"] = "Smart Monitoring Alert"
    email["From"] = sender
    email["To"] = recipient
    email.set_content(message)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=8) as server:
        server.starttls()
        server.login(sender, password)
        server.send_message(email)


def _send_telegram_alert(message, token, chat_id):
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    requests.post(url, data={"chat_id": chat_id, "text": message}, timeout=8)


def _dispatch_alert(message, settings):
    # Keep camera pipeline responsive: realtime path should only enqueue alerts.
    # Actual network delivery (SMTP/Telegram) should be handled by worker/manual retry.
    if settings.get("email_enabled"):
        email_payload = {
            "smtp_host": settings.get("smtp_host", ""),
            "smtp_port": int(settings.get("smtp_port", 587)),
            "smtp_sender": settings.get("smtp_sender", ""),
            "smtp_password": settings.get("smtp_password", ""),
            "smtp_recipient": settings.get("smtp_recipient", ""),
        }
        _enqueue_notification("alert", "email", message, "Medium", payload=email_payload)

    if settings.get("telegram_enabled"):
        telegram_payload = {
            "telegram_token": settings.get("telegram_token", ""),
            "telegram_chat_id": settings.get("telegram_chat_id", ""),
        }
        _enqueue_notification("alert", "telegram", message, "Medium", payload=telegram_payload)


@st.cache_data(ttl=30)
def _startup_health():
    checks = []

    # Database health
    try:
        conn = _db_connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT 1")
        conn.close()
        checks.append(("Database", "OK", "SQLite initialized"))
    except Exception as e:
        checks.append(("Database", "Error", str(e)))

    # Model file health
    model_path = BASE_DIR / "yolov8n.pt"
    if model_path.exists():
        checks.append(("YOLO model", "OK", str(model_path.name)))
    else:
        checks.append(("YOLO model", "Missing", str(model_path)))

    # Dataset files health
    dataset_paths = [
        BASE_DIR / "datasets" / "environment.csv",
        BASE_DIR / "datasets" / "energy.csv",
        BASE_DIR / "datasets" / "machine_sensor.csv",
    ]
    missing = [p.name for p in dataset_paths if not p.exists()]
    if missing:
        checks.append(("Datasets", "Partial", f"Missing: {', '.join(missing)}"))
    else:
        checks.append(("Datasets", "OK", "All default datasets found"))

    if PRODUCTION_MODE:
        if APP_SECRET_KEY == "dev-not-secure-change-me":
            checks.append(("Security", "Error", "APP_SECRET_KEY uses default value"))
        else:
            checks.append(("Security", "OK", "APP_SECRET_KEY configured"))

        if not os.getenv("SMTP_SENDER"):
            checks.append(("Notification Email", "Partial", "SMTP_SENDER missing"))
        else:
            checks.append(("Notification Email", "OK", "SMTP sender configured"))

    return checks


def _build_daily_pdf_report(events_df):
    try:
        from fpdf import FPDF
    except Exception:
        return None

    def _safe_text(value, max_len=120):
        text = str(value).replace("\r", " ").replace("\n", " ").strip()
        # Keep printable ASCII to avoid PDF rendering issues with unsupported glyphs.
        text = "".join(ch for ch in text if 32 <= ord(ch) <= 126)
        if len(text) > max_len:
            text = text[: max_len - 3] + "..."
        return text

    def _line(pdf_obj, text, h=6):
        # Reset x each time to avoid edge cases where the cursor drifts too far right.
        pdf_obj.set_x(pdf_obj.l_margin)
        width = max(10, pdf_obj.w - pdf_obj.l_margin - pdf_obj.r_margin)
        pdf_obj.multi_cell(width, h, _safe_text(text))

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("helvetica", "B", 14)
    _line(pdf, "Smart Monitoring Daily Event Report", h=8)
    pdf.set_font("helvetica", size=11)
    _line(pdf, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", h=7)
    pdf.ln(3)

    total = len(events_df)
    intrusions = int(events_df["event"].str.contains("INTRUSION", na=False).sum()) if not events_df.empty else 0
    _line(pdf, f"Total events: {total}", h=7)
    _line(pdf, f"Intrusions: {intrusions}", h=7)
    pdf.ln(4)

    if not events_df.empty:
        by_hour = events_df.groupby("hour").size().reindex(range(24), fill_value=0)
        pdf.set_font("helvetica", "B", 11)
        _line(pdf, "Events by hour", h=7)
        pdf.set_font("helvetica", size=10)
        for hour, count in by_hour.items():
            _line(pdf, f"{int(hour):02d}:00 - {count}", h=6)

        pdf.ln(3)
        pdf.set_font("helvetica", "B", 11)
        _line(pdf, "Recent events", h=7)
        pdf.set_font("helvetica", size=9)
        recent = events_df.sort_values("timestamp", ascending=False).head(30)
        for _, row in recent.iterrows():
            ts = row["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
            cam = row.get("camera", "")
            details = f" | Cam {cam}" if pd.notna(cam) and str(cam) != "" else ""
            line = f"{ts} | {row['event']}{details}"
            _line(pdf, line, h=5)

    raw = pdf.output()
    if isinstance(raw, str):
        return raw.encode("latin-1", errors="ignore")
    return bytes(raw)


@st.cache_data(ttl=5)
def _load_detection_events(log_path=LOG_PATH, max_rows=EVENT_QUERY_LIMIT):
    conn = _db_connect(DB_PATH)
    df_db = pd.read_sql_query(
        """
        SELECT
            id,
            timestamp,
            event,
            camera_id AS camera,
            details,
            severity,
            event_type,
            zone_id,
            person_name,
            person_id,
            snapshot_path,
            rule_name,
            metadata_json
        FROM event_log
        WHERE COALESCE(is_deleted,0) = 0
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        conn,
        params=(int(max(1, max_rows)),),
    )
    conn.close()

    if not df_db.empty:
        df_db["timestamp"] = pd.to_datetime(df_db["timestamp"], errors="coerce")
        df_db = df_db.dropna(subset=["timestamp"])
        df_db = df_db.sort_values("timestamp", ascending=True)
        df_db["date"] = df_db["timestamp"].dt.date
        df_db["hour"] = df_db["timestamp"].dt.hour
        return df_db

    events = []
    if not os.path.exists(log_path):
        return pd.DataFrame(
            columns=["timestamp", "event", "camera", "details", "severity", "event_type", "date", "hour"]
        )

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if "->" not in line:
            continue
        ts_text, event = [part.strip() for part in line.split("->", 1)]
        ts = pd.to_datetime(ts_text, errors="coerce")
        if pd.isna(ts):
            continue
        events.append(
            {
                "timestamp": ts,
                "event": event,
                "camera": None,
                "details": "",
                "severity": "Low",
                "event_type": "legacy",
            }
        )

    df = pd.DataFrame(events)
    if df.empty:
        return pd.DataFrame(
            columns=["timestamp", "event", "camera", "details", "severity", "event_type", "date", "hour"]
        )

    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    return df


def _clear_event_logs():
    try:
        if os.path.exists(LOG_PATH):
            with open(LOG_PATH, "w", encoding="utf-8") as f:
                f.write("")
    except Exception:
        pass

    _init_event_db()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "UPDATE event_log SET is_deleted = 1, deleted_at = ?, deleted_by = ? WHERE COALESCE(is_deleted,0) = 0",
        (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "system"),
    )
    conn.commit()
    conn.close()


def _environment_alerts(latest_row, temp_max, humidity_max, air_quality_max):
    alerts = []
    if "temperature" in latest_row.index and latest_row["temperature"] > temp_max:
        alerts.append(f"Temperature high: {latest_row['temperature']:.1f} C")
    if "humidity" in latest_row.index and latest_row["humidity"] > humidity_max:
        alerts.append(f"Humidity high: {latest_row['humidity']:.1f}%")
    if "air_quality" in latest_row.index and latest_row["air_quality"] > air_quality_max:
        alerts.append(f"Air quality risk: {latest_row['air_quality']:.1f}")
    if "co2" in latest_row.index and latest_row["co2"] > 1200:
        alerts.append(f"CO2 high: {latest_row['co2']:.0f} ppm")
    return alerts


menu = [
    "Home",
    "Admin Control Center",
    "User Management",
    "Observability",
    "Motion Detection",
    "Event Investigation",
    "Rules Engine",
    "Environmental Monitoring",
    "Real-Time Environment",
    "Energy Prediction",
    "Predictive Maintenance",
    "AI Assistant",
]

menu_labels = {
    "Home": "📊 Dashboard",
    "Admin Control Center": "🛡️ Admin Control",
    "User Management": "👤 User Management",
    "Observability": "📈 Observability",
    "Motion Detection": "🎥 Motion Detection",
    "Event Investigation": "🔍 Event Investigation",
    "Rules Engine": "⚙️ Rules Engine",
    "Environmental Monitoring": "🌿 Environment",
    "Real-Time Environment": "📡 Live Environment",
    "Energy Prediction": "⚡ Energy",
    "Predictive Maintenance": "🛠️ Maintenance",
    "AI Assistant": "💬 AI Assistant",
}

@st.cache_resource
def _bootstrap_databases():
    _init_user_db()
    _seed_role_permissions()
    _init_event_db()


_bootstrap_databases()
if AUTO_PROCESS_QUEUE_ON_STARTUP:
    try:
        _process_notification_queue(max_items=max(1, STARTUP_QUEUE_MAX_ITEMS))
    except Exception:
        logger.exception("Notification queue processing failed during startup loop")

if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if "auth_profile" not in st.session_state:
    st.session_state.auth_profile = None
if "auth_view" not in st.session_state:
    st.session_state.auth_view = "landing"
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"
if "auth_last_seen" not in st.session_state:
    st.session_state.auth_last_seen = None
if "pending_2fa_user" not in st.session_state:
    st.session_state.pending_2fa_user = ""
if "pending_2fa_profile" not in st.session_state:
    st.session_state.pending_2fa_profile = None
if "last_reset_token" not in st.session_state:
    st.session_state.last_reset_token = ""

if st.session_state.auth_user and st.session_state.auth_last_seen:
    idle_secs = time.time() - float(st.session_state.auth_last_seen)
    if idle_secs > (SESSION_TIMEOUT_MINUTES * 60):
        st.warning("Session timed out for security. Please sign in again.")
        st.session_state.auth_user = None
        st.session_state.auth_profile = None
        st.session_state.auth_view = "auth"
        st.session_state.auth_mode = "login"
        st.session_state.auth_last_seen = None
        st.rerun()

if st.session_state.auth_user:
    st.session_state.auth_last_seen = time.time()

header_left, header_right = st.columns([6, 1])
with header_left:
    st.write("### Project Theme")
    st.write(
        "A unified AI platform for security surveillance, environmental intelligence, "
        "energy forecasting, and predictive maintenance."
    )

with header_right:
    if st.session_state.auth_user:
        profile = st.session_state.auth_profile or {}
        display_name = profile.get("full_name") or st.session_state.auth_user
        st.caption(f"Signed in as {display_name}")
        if st.button("Sign out", key="top_sign_out"):
            st.session_state.auth_user = None
            st.session_state.auth_profile = None
            st.session_state.auth_view = "landing"
            st.rerun()
    else:
        if st.session_state.auth_view == "auth":
            if st.button("Back", key="top_back_auth"):
                st.session_state.auth_view = "landing"
                st.rerun()
        else:
            if st.button("Sign in", key="top_sign_in"):
                st.session_state.auth_view = "auth"
                st.session_state.auth_mode = "login"
                st.rerun()

if st.session_state.auth_user is None:
    if st.session_state.auth_view == "auth":
        st.markdown("<div class='auth-title'>Sign in to Continue</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='auth-subtitle'>Create a new account or login if you already registered</div>",
            unsafe_allow_html=True,
        )

        _, auth_center, _ = st.columns([0.45, 3.2, 0.45])
        with auth_center:
            st.markdown("<div class='auth-shell'>", unsafe_allow_html=True)
            nav_a, nav_b, nav_c = st.columns([1, 1, 1.6])
            if nav_a.button("Login", key="auth_nav_login", type="primary" if st.session_state.auth_mode == "login" else "secondary"):
                st.session_state.auth_mode = "login"
                st.rerun()
            if nav_b.button("Register", key="auth_nav_register", type="primary" if st.session_state.auth_mode == "register" else "secondary"):
                st.session_state.auth_mode = "register"
                st.rerun()
            if nav_c.button("Reset Password", key="auth_nav_reset", type="secondary"):
                st.session_state.auth_mode = "reset_request"
                st.rerun()

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            _form_col, side_col = st.columns([2.0, 1.0])

            with side_col:
                st.markdown(
                    """
                    <div class="auth-side-panel">
                        <div class="auth-side-title">Secure Access</div>
                        <div class="auth-side-item">• Role-based login for Admin, Operator, and Viewer</div>
                        <div class="auth-side-item">• Optional 2FA OTP verification</div>
                        <div class="auth-side-item">• Account lockout after repeated failed attempts</div>
                        <div class="auth-side-item">• Secure token-based password reset flow</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            auth_card = st.container(border=True)
            with auth_card:
                if st.session_state.auth_mode == "login":
                    st.markdown("<div class='auth-mode-title'>Login</div>", unsafe_allow_html=True)
                    st.markdown("<div class='auth-mode-sub'>Use your username/email and password to continue.</div>", unsafe_allow_html=True)
                    with st.form("login_form"):
                        user_in = st.text_input("Username or Email", key="login_user")
                        pass_in = st.text_input("Password", type="password", key="login_pass")
                        login_btn = st.form_submit_button("Login")

                    st.markdown("<div class='forgot-link'>Forgot Password? Use secure reset token flow.</div>", unsafe_allow_html=True)

                    if login_btn:
                        valid, normalized_user, profile, error_msg = _authenticate_user(user_in, pass_in)
                        if valid:
                            if _is_2fa_required(profile):
                                secret = profile.get("twofa_secret") or _ensure_user_2fa_secret(normalized_user)
                                profile["twofa_secret"] = secret
                                profile["twofa_enabled"] = 1
                                st.session_state.pending_2fa_user = normalized_user
                                st.session_state.pending_2fa_profile = profile
                                st.session_state.auth_mode = "otp_verify"
                                st.rerun()
                            else:
                                st.session_state.auth_user = normalized_user
                                st.session_state.auth_profile = profile
                                st.session_state.auth_view = "app"
                                st.rerun()
                        else:
                            st.error(error_msg)

                    st.write("---")
                    st.caption("Don't have an account?")
                    if st.button("Create an account", key="go_register"):
                        st.session_state.auth_mode = "register"
                        st.rerun()

                    if st.button("Forgot Password", key="go_reset_request"):
                        st.session_state.auth_mode = "reset_request"
                        st.rerun()

                elif st.session_state.auth_mode == "otp_verify":
                    st.markdown("<div class='auth-mode-title'>Two-Factor Verification</div>", unsafe_allow_html=True)
                    st.markdown("<div class='auth-mode-sub'>Enter the OTP from your authenticator app.</div>", unsafe_allow_html=True)
                    pending_user = st.session_state.pending_2fa_user
                    pending_profile = st.session_state.pending_2fa_profile or {}
                    if not pending_user:
                        st.info("No pending 2FA session. Please login again.")
                        if st.button("Back to Login", key="otp_back_login"):
                            st.session_state.auth_mode = "login"
                            st.rerun()
                    else:
                        with st.form("otp_verify_form"):
                            otp_code = st.text_input("Enter 6-digit OTP", max_chars=8)
                            otp_submit = st.form_submit_button("Verify OTP")

                        if otp_submit:
                            if _verify_totp_code(pending_profile.get("twofa_secret", ""), otp_code):
                                st.session_state.auth_user = pending_user
                                st.session_state.auth_profile = pending_profile
                                st.session_state.pending_2fa_user = ""
                                st.session_state.pending_2fa_profile = None
                                st.session_state.auth_view = "app"
                                st.session_state.auth_mode = "login"
                                _record_audit_log(pending_user, "2fa_success", pending_user, "otp verified")
                                st.rerun()
                            else:
                                _record_audit_log(pending_user, "2fa_failed", pending_user, "invalid otp")
                                st.error("Invalid OTP code")

                        with st.expander("Need setup code for authenticator app?", expanded=False):
                            st.code(pending_profile.get("twofa_secret", ""))

                        if st.button("Cancel", key="otp_cancel"):
                            st.session_state.pending_2fa_user = ""
                            st.session_state.pending_2fa_profile = None
                            st.session_state.auth_mode = "login"
                            st.rerun()

                elif st.session_state.auth_mode == "reset_request":
                    st.markdown("<div class='auth-mode-title'>Password Reset Request</div>", unsafe_allow_html=True)
                    st.markdown("<div class='auth-mode-sub'>Generate a secure reset token for your account.</div>", unsafe_allow_html=True)
                    with st.form("reset_request_form"):
                        reset_login_id = st.text_input("Username or Email")
                        reset_req_btn = st.form_submit_button("Generate Reset Token")

                    if reset_req_btn:
                        ok, msg, token = _create_password_reset_token(reset_login_id)
                        if ok:
                            st.success(msg)
                            st.session_state.last_reset_token = token
                            smtp_sender = os.getenv("SMTP_SENDER", "")
                            smtp_password = os.getenv("SMTP_PASSWORD", "")
                            smtp_recipient = os.getenv("SMTP_RECIPIENT", "")
                            smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
                            smtp_port = int(os.getenv("SMTP_PORT", "587"))
                            sent = False
                            if smtp_sender and smtp_password and smtp_recipient:
                                try:
                                    _send_email_alert(
                                        f"Password reset token: {token}",
                                        smtp_host,
                                        smtp_port,
                                        smtp_sender,
                                        smtp_password,
                                        smtp_recipient,
                                    )
                                    sent = True
                                except Exception:
                                    logger.exception("Password reset email send failed")
                            if sent:
                                st.info("Reset token sent by email.")
                            else:
                                st.warning("SMTP not configured. Use this token now:")
                                st.code(token)
                            st.session_state.auth_mode = "reset_confirm"
                        else:
                            st.info(msg)

                    if st.button("Back to Login", key="reset_req_back"):
                        st.session_state.auth_mode = "login"
                        st.rerun()

                elif st.session_state.auth_mode == "reset_confirm":
                    st.markdown("<div class='auth-mode-title'>Reset Password</div>", unsafe_allow_html=True)
                    st.markdown("<div class='auth-mode-sub'>Submit token and set a new secure password.</div>", unsafe_allow_html=True)
                    with st.form("reset_confirm_form"):
                        token_in = st.text_input("Reset Token")
                        new_pass = st.text_input("New Password", type="password")
                        confirm_new_pass = st.text_input("Confirm New Password", type="password")
                        reset_confirm_btn = st.form_submit_button("Reset Password")

                    if reset_confirm_btn:
                        if new_pass != confirm_new_pass:
                            st.error("Password and Confirm Password must match")
                        else:
                            ok, msg = _reset_password_with_token(token_in, new_pass)
                            if ok:
                                st.success(msg)
                                st.session_state.auth_mode = "login"
                                st.rerun()
                            else:
                                st.error(msg)

                    if st.button("Back to Login", key="reset_confirm_back"):
                        st.session_state.auth_mode = "login"
                        st.rerun()

                else:
                    st.markdown("<div class='auth-mode-title'>Create Account</div>", unsafe_allow_html=True)
                    st.markdown("<div class='auth-mode-sub'>Register and choose your initial access role.</div>", unsafe_allow_html=True)
                    with st.form("register_form"):
                        new_user = st.text_input("Username", key="reg_user")
                        new_full_name = st.text_input("Full Name", key="reg_full_name")
                        new_email = st.text_input("Email", key="reg_email")
                        new_phone = st.text_input("Phone Number", key="reg_phone")
                        new_role = st.selectbox("Role", ["Viewer", "Operator"], index=0)
                        new_pass = st.text_input("Password", type="password", key="reg_pass")
                        confirm_pass = st.text_input("Confirm Password", type="password", key="reg_confirm_pass")
                        create_btn = st.form_submit_button("Create Account")

                    if create_btn:
                        if new_pass != confirm_pass:
                            st.error("Password and Confirm Password must match")
                        else:
                            ok, msg = _register_user(
                                new_user,
                                new_pass,
                                new_full_name,
                                new_email,
                                new_phone,
                                new_role,
                            )
                            if ok:
                                st.success(msg)
                                st.session_state.auth_mode = "login"
                            else:
                                st.error(msg)

                    st.write("---")
                    st.caption("Already registered?")
                    if st.button("Go to Login", key="go_login"):
                        st.session_state.auth_mode = "login"
                        st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Click Sign in at the top-right to open the login page.")
        st.write("### What this project does")
        st.write(
            "- Detects motion and intrusions from camera streams\n"
            "- Monitors environmental data and anomalies\n"
            "- Predicts energy usage\n"
            "- Estimates machine failure risk"
        )

    st.stop()

profile = st.session_state.auth_profile or {}
current_role = profile.get("role", "Viewer")
allowed_modules = _allowed_modules_for_role(current_role)
role_menu = [m for m in menu if m in allowed_modules and (_is_module_enabled(m) or m in {"Home", "Admin Control Center"})]
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <div class="sidebar-brand-title">AI Command Center</div>
        <div class="sidebar-brand-sub">Realtime Security and Operations</div>
    </div>
    """,
    unsafe_allow_html=True,
)
choice = st.sidebar.selectbox("Select Module", role_menu, format_func=lambda x: menu_labels.get(x, x))
st.sidebar.markdown(f"<div class='sidebar-role'>Role: {current_role}</div>", unsafe_allow_html=True)

if st.session_state.auth_profile:
    with st.sidebar.expander("My profile", expanded=False):
        st.write(f"Name: {st.session_state.auth_profile.get('full_name', '')}")
        st.write(f"Email: {st.session_state.auth_profile.get('email', '')}")
        st.write(f"Phone: {st.session_state.auth_profile.get('phone', '')}")
        st.write(f"Role: {st.session_state.auth_profile.get('role', 'Viewer')}")

# ---------------- HOME ---------------- #
if choice == "Home":
    st.markdown("<div class='dashboard-shell'>", unsafe_allow_html=True)

    profile = st.session_state.auth_profile or {}
    display_name = profile.get("full_name") or st.session_state.auth_user or "User"

    st.markdown(
        f"""
        <div class="top-header">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:12px;">
                <div>
                    <div style="font-size:1.1rem; font-weight:700; color:#0f172a;">Welcome back, {display_name}</div>
                    <div class="meta"><span class="pulse-dot"></span>AI systems active • Productivity workspace ready</div>
                </div>
                <div class="avatar-stack">
                    <div class="avatar-chip avatar-a">A</div>
                    <div class="avatar-chip avatar-b">B</div>
                    <div class="avatar-chip avatar-c">C</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    events_df = _load_detection_events()
    intrusion_count = int((events_df["event"].str.contains("INTRUSION", na=False)).sum()) if not events_df.empty else 0
    signals = _build_unified_signals(events_df)

    card_cols = st.columns(4)
    card_payload = [
        ("Total Alerts Today", str(signals["alerts_today"])),
        ("Intrusions", str(intrusion_count)),
        ("Active Cameras", str(signals["active_cameras"])),
        ("Env Status", signals["environment_status"]),
    ]

    for col, (title, value) in zip(card_cols, card_payload):
        with col:
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="metric-title">{title}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    _render_task_management_table()
    st.write("### System Health")
    health = _startup_health()
    for name, state, detail in health:
        if state == "OK":
            st.success(f"{name}: {state} - {detail}")
        elif state == "Partial":
            st.warning(f"{name}: {state} - {detail}")
        else:
            st.error(f"{name}: {state} - {detail}")
    trend_txt = signals["energy_trend"]
    avg_energy = f"{signals['avg_energy']:.2f} kWh" if isinstance(signals["avg_energy"], float) else "Unavailable"
    st.write("### Unified AI Signals")
    s1, s2 = st.columns(2)
    s1.info(f"Energy trend: {trend_txt} | Avg usage: {avg_energy}")
    s2.info(f"AI prediction: {signals['ai_prediction']}")
    st.info("Tip: Open Motion Detection to monitor live feeds and track priority alerts in real time.")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- ADMIN CONTROL CENTER ---------------- #
elif choice == "Admin Control Center":
    _render_module_header(
        "Admin Control Center",
        "Central place for permissions, system configuration, notification controls, data access, audit logs, and security settings.",
    )

    if current_role != "Admin":
        st.error("Only Admin can access Admin Control Center.")
        st.stop()

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
        [
            "Role Permissions",
            "System Config",
            "Data Access",
            "Notifications",
            "Audit Logs",
            "Security",
            "Backup/Restore",
            "Governance",
        ]
    )

    with tab1:
        st.write("### Role & Permission Control")
        perms_df = _get_role_permissions_df()
        st.dataframe(perms_df, width="stretch")
        role_sel = st.selectbox("Role", ["Admin", "Operator", "Viewer"], key="perm_role_sel")
        module_sel = st.selectbox("Module", menu, key="perm_module_sel")
        current_perm = perms_df[(perms_df["role"] == role_sel) & (perms_df["module"] == module_sel)]
        default_can = int(current_perm.iloc[0]["can_access"]) == 1 if not current_perm.empty else False
        can_access = st.checkbox("Can access", value=default_can, key="perm_can_access")
        if st.button("Save Permission", key="perm_save_btn"):
            _set_role_permission(role_sel, module_sel, can_access, actor=st.session_state.auth_user)
            st.success("Permission updated.")
            st.rerun()

    with tab2:
        st.write("### System Configuration")
        for mod in menu:
            if mod == "Admin Control Center":
                continue
            key = _module_setting_key(mod)
            enabled = _get_setting(key, "1") != "0"
            new_enabled = st.checkbox(f"Enable module: {mod}", value=enabled, key=f"cfg_{key}")
            if new_enabled != enabled:
                _set_setting(key, "1" if new_enabled else "0", actor=st.session_state.auth_user)

        st.write("### Alert + Report Settings")
        notify_high_cpu = st.checkbox(
            "Enable high CPU temperature alert",
            value=_get_setting("alert_high_cpu_temp", "1") != "0",
            key="cfg_high_cpu",
        )
        if st.button("Save System Settings", key="save_system_cfg"):
            _set_setting("alert_high_cpu_temp", "1" if notify_high_cpu else "0", actor=st.session_state.auth_user)
            st.success("System settings saved.")

    with tab3:
        st.write("### Full Data Access")
        users_df = _get_users_df()
        events_df = _load_detection_events()
        export_users_df = _mask_pii_dataframe(users_df) if MASK_PII_EXPORTS else users_df
        export_events_df = _mask_pii_dataframe(events_df) if MASK_PII_EXPORTS else events_df
        st.write(f"Users: {len(users_df)} | Events: {len(events_df)}")
        st.download_button(
            "Export Users CSV",
            export_users_df.to_csv(index=False).encode("utf-8"),
            file_name="users_export.csv",
            mime="text/csv",
        )
        st.download_button(
            "Export Events CSV",
            export_events_df.to_csv(index=False).encode("utf-8"),
            file_name="events_export.csv",
            mime="text/csv",
        )

        st.write("### Recover Deleted Users")
        deleted_users_df = _load_deleted_users_df()
        st.dataframe(deleted_users_df, width="stretch")
        deleted_usernames = deleted_users_df["username"].tolist() if not deleted_users_df.empty else []
        if deleted_usernames:
            restore_user_sel = st.selectbox("Deleted user", deleted_usernames, key="restore_user_sel")
            if st.button("Restore User", key="restore_user_btn"):
                ok, msg = _restore_user_account(restore_user_sel, st.session_state.auth_user)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        st.write("### Recover Deleted Events")
        deleted_events_df = _load_deleted_events_df(300)
        st.dataframe(deleted_events_df, width="stretch")
        if not deleted_events_df.empty:
            event_ids = deleted_events_df["id"].astype(int).tolist()
            restore_event_sel = st.selectbox("Deleted event id", event_ids, key="restore_event_sel")
            if st.button("Restore Event", key="restore_event_btn"):
                ok, msg = _restore_event(int(restore_event_sel), st.session_state.auth_user)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with tab4:
        st.write("### Notification Management")
        noti_df = _load_notification_logs(500)
        st.dataframe(noti_df, width="stretch")
        channel = st.selectbox("Test channel", ["in_app", "email", "telegram"], key="test_channel")
        test_msg = st.text_input("Test message", value="Admin test notification", key="test_msg")
        sev = st.selectbox("Severity", ["Low", "Medium", "High", "Critical"], key="test_sev")
        if st.button("Send Test Notification", key="send_test_notification"):
            _log_notification("test", channel, test_msg, sev)
            _record_audit_log(st.session_state.auth_user, "send_test_notification", channel, test_msg)
            st.success("Test notification recorded.")

    with tab5:
        st.write("### Audit & Logs")
        audit_df = _load_audit_logs(500)
        st.dataframe(audit_df, width="stretch")

    with tab6:
        st.write("### Security Control")
        two_fa_admin = st.checkbox(
            "Require 2FA for Admin (policy toggle)",
            value=_get_setting("security_admin_2fa_enabled", "0") == "1",
            key="security_2fa_admin",
        )
        restrict_sensitive = st.checkbox(
            "Restrict sensitive modules to Admin only",
            value=_get_setting("security_restrict_sensitive", "0") == "1",
            key="security_sensitive_only",
        )
        if st.button("Save Security Settings", key="save_security_cfg"):
            _set_setting("security_admin_2fa_enabled", "1" if two_fa_admin else "0", actor=st.session_state.auth_user)
            _set_setting("security_restrict_sensitive", "1" if restrict_sensitive else "0", actor=st.session_state.auth_user)
            st.success("Security settings updated.")

    with tab7:
        st.write("### Database Backup & Restore")
        db_file = Path(DB_PATH)
        if db_file.exists():
            st.download_button(
                "Download Database Backup",
                data=db_file.read_bytes(),
                file_name="events_backup_live.db",
                mime="application/octet-stream",
            )

        upload_db = st.file_uploader("Upload DB for one-click restore", type=["db", "sqlite", "sqlite3"], key="db_restore_upload")
        if st.button("Restore Uploaded Database", key="restore_uploaded_db"):
            if upload_db is None:
                st.error("Upload a database file first")
            else:
                ok, msg = _restore_database(upload_db.getvalue())
                if ok:
                    _record_audit_log(st.session_state.auth_user, "restore_database", "events.db", "database restored from upload")
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with tab8:
        st.write("### Data Governance")
        retention_days = st.number_input("Event retention days", min_value=7, max_value=3650, value=EVENT_RETENTION_DAYS, step=1)
        if st.button("Run Retention Now", key="run_retention_now"):
            affected = _run_retention_policy(retention_days=int(retention_days), actor=st.session_state.auth_user)
            st.success(f"Retention completed. Soft-deleted {affected} old event(s).")

        st.write("### Privacy Export Policy")
        st.info(f"PII masking for exports is {'enabled' if MASK_PII_EXPORTS else 'disabled'} via MASK_PII_EXPORTS env setting.")

# ---------------- USER MANAGEMENT ---------------- #
elif choice == "User Management":
    _render_module_header(
        "Admin User Management",
        "Manage users, roles, profile data, and account lifecycle from one admin console.",
    )

    if current_role != "Admin":
        st.error("Only Admin can access User Management.")
        st.stop()

    users_df = _get_users_df()
    st.write("### Current Users")
    st.dataframe(users_df, width="stretch")

    st.write("### Add New User")
    with st.form("admin_create_user_form"):
        create_username = st.text_input("Username", key="admin_create_username")
        create_full_name = st.text_input("Full Name", key="admin_create_full_name")
        create_email = st.text_input("Email", key="admin_create_email")
        create_phone = st.text_input("Phone", key="admin_create_phone")
        create_role = st.selectbox("Role", ["Viewer", "Operator", "Admin"], key="admin_create_role")
        create_password = st.text_input("Password", type="password", key="admin_create_password")
        create_submit = st.form_submit_button("Create User")

    if create_submit:
        ok, msg = _register_user(
            create_username,
            create_password,
            create_full_name,
            create_email,
            create_phone,
            create_role,
        )
        if ok:
            _record_audit_log(st.session_state.auth_user, "create_user", create_username, f"role={create_role}")
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)

    usernames = users_df["username"].tolist() if not users_df.empty else []
    if not usernames:
        st.info("No users found.")
        st.stop()

    selected_user = st.selectbox("Select user", usernames, key="admin_selected_user")
    selected_row = users_df[users_df["username"] == selected_user].iloc[0]

    st.write("### Edit User")
    with st.form("admin_edit_user_form"):
        edit_full_name = st.text_input("Full Name", value=str(selected_row.get("full_name") or ""))
        edit_email = st.text_input("Email", value=str(selected_row.get("email") or ""))
        edit_phone = st.text_input("Phone", value=str(selected_row.get("phone") or ""))
        edit_role = st.selectbox(
            "Role",
            ["Viewer", "Operator", "Admin"],
            index=["Viewer", "Operator", "Admin"].index((selected_row.get("role") or "Viewer").title()),
        )
        edit_active = st.checkbox("Active account", value=int(selected_row.get("is_active", 1) or 0) == 1)
        edit_twofa = st.checkbox("2FA enabled", value=int(selected_row.get("twofa_enabled", 0) or 0) == 1)
        edit_password = st.text_input("New Password (optional)", type="password")
        edit_submit = st.form_submit_button("Save Changes")

    with st.expander("2FA onboarding for selected user", expanded=False):
        secret = _ensure_user_2fa_secret(selected_user)
        uri = _build_totp_uri(selected_user, secret)
        qr_img = _generate_qr_image(uri)
        if qr_img is not None:
            st.image(qr_img, caption=f"Scan in Authenticator app for user: {selected_user}")
        else:
            st.warning("Install qrcode package to render QR image. Secret is shown below.")
        st.code(secret)
        st.caption("Manual setup key above can be used in Google/Microsoft Authenticator.")

    if edit_submit:
        ok, msg = _update_user_account(
            target_username=selected_user,
            full_name=edit_full_name,
            email=edit_email,
            phone=edit_phone,
            role=edit_role,
            is_active=1 if edit_active else 0,
            twofa_enabled=1 if edit_twofa else 0,
            new_password=edit_password,
            actor_username=st.session_state.auth_user,
        )
        if ok:
            st.success(msg)
            if st.session_state.auth_user == selected_user:
                st.session_state.auth_profile["full_name"] = edit_full_name
                st.session_state.auth_profile["email"] = edit_email
                st.session_state.auth_profile["phone"] = edit_phone
                st.session_state.auth_profile["role"] = edit_role
                st.session_state.auth_profile["twofa_enabled"] = 1 if edit_twofa else 0
                if not edit_active:
                    st.session_state.auth_user = None
                    st.session_state.auth_profile = None
                    st.session_state.auth_view = "auth"
            st.rerun()
        else:
            st.error(msg)

    st.write("### Remove User")
    st.warning("Deletion is soft-delete and recoverable from Admin Control Center.")
    confirm_input = st.text_input("Type username to confirm deletion", value="", key="delete_confirm_name")
    delete_btn = st.button("Delete Selected User", type="secondary")
    if delete_btn:
        if confirm_input.strip().lower() != selected_user.lower():
            st.error("Confirmation text does not match selected username")
        else:
            ok, msg = _delete_user_account(selected_user, st.session_state.auth_user)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

# ---------------- OBSERVABILITY ---------------- #
elif choice == "Observability":
    _render_module_header(
        "Realtime Observability",
        "Track queue depth, camera health, auth failures, and operational metrics.",
    )

    metrics = _get_observability_metrics()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Queue Depth", int(metrics.get("queue_depth", 0)))
    c2.metric("Failed Notifications", int(metrics.get("failed_notifications", 0)))
    c3.metric("Auth Failures (24h)", int(metrics.get("auth_fail_24h", 0)))
    c4.metric("Intrusions (24h)", int(metrics.get("intrusions_24h", 0)))

    d1, d2 = st.columns(2)
    d1.metric("Active Cameras", int(metrics.get("active_cameras", 0)))
    d2.metric("Avg Camera FPS", float(metrics.get("avg_camera_fps", 0.0)))

    st.write("### Notification Queue Snapshot")
    conn = sqlite3.connect(DB_PATH)
    queue_df = pd.read_sql_query(
        """
        SELECT id, created_at, channel, severity, status, retry_count, next_retry_at, last_error
        FROM notification_queue
        ORDER BY id DESC
        LIMIT 100
        """,
        conn,
    )
    conn.close()
    st.dataframe(queue_df, width="stretch")

    if st.button("Process Queue Now", key="obs_process_queue"):
        _process_notification_queue(max_items=50)
        st.success("Queue processing run completed.")
        st.rerun()

# ---------------- ADVANCED CCTV SYSTEM ---------------- #
elif choice == "Motion Detection":
    _render_module_header(
        "AI CCTV with Face Recognition + Security Zone",
        "Monitor live camera streams, detect intrusions, and export incident analytics.",
    )

    cooldown_secs = st.sidebar.slider("Alert cooldown (seconds)", 3, 30, 10)
    zone_padding = st.sidebar.slider("Security zone size", 20, 45, 30)
    restricted_zone_name = st.sidebar.selectbox("Restricted zone profile", ["Server Room", "Data Lab", "Main Vault"])
    night_start_hour = st.sidebar.slider("Night mode start (hour)", 0, 23, 22)
    night_end_hour = st.sidebar.slider("Night mode end (hour)", 0, 23, 6)
    show_zone = st.sidebar.checkbox("Show security zone", True)
    num_cameras = st.sidebar.slider("Number of camera streams", 1, 3, 1)
    inference_step = st.sidebar.slider("Inference every N frame(s)", 1, 5, MOTION_INFERENCE_STEP_DEFAULT)

    st.sidebar.write("### Alert Channels")
    email_enabled = st.sidebar.checkbox("Email alerts", False)
    smtp_host = st.sidebar.text_input("SMTP host", value=os.getenv("SMTP_HOST", "smtp.gmail.com"))
    smtp_port = st.sidebar.number_input("SMTP port", value=int(os.getenv("SMTP_PORT", "587")), min_value=1, step=1)
    smtp_sender = st.sidebar.text_input("SMTP sender", value=os.getenv("SMTP_SENDER", ""))
    smtp_password = st.sidebar.text_input("SMTP password", type="password", value=os.getenv("SMTP_PASSWORD", ""))
    smtp_recipient = st.sidebar.text_input("SMTP recipient", value=os.getenv("SMTP_RECIPIENT", ""))

    smtp_sender_clean = (smtp_sender or "").strip()
    smtp_password_clean = (smtp_password or "").strip()
    smtp_recipient_clean = (smtp_recipient or "").strip()
    smtp_ready = bool(smtp_host and smtp_sender_clean and smtp_password_clean and smtp_recipient_clean)
    gmail_mode = "gmail" in (smtp_host or "").lower()

    if email_enabled:
        if not smtp_ready:
            st.sidebar.warning("Fill SMTP sender, password, and recipient to enable email alerts.")
        if gmail_mode and len(smtp_password_clean.replace(" ", "")) < 16:
            st.sidebar.info("Gmail requires a 16-character App Password when 2-Step Verification is enabled.")

        test_btn = st.sidebar.button(
            "Send test email now",
            key="smtp_test_btn",
            type="primary",
            disabled=not smtp_ready,
        )
        if test_btn:
            try:
                _send_email_alert(
                    "Test alert from AI Smart System: SMTP is working.",
                    smtp_host,
                    int(smtp_port),
                    smtp_sender_clean,
                    smtp_password_clean,
                    smtp_recipient_clean,
                )
                st.sidebar.success("Test email sent successfully.")
            except Exception as exc:
                msg = str(exc)
                if "Application-specific password required" in msg:
                    st.sidebar.error("SMTP failed: Gmail App Password required.")
                    st.sidebar.caption("Use Google Account > Security > App passwords, then paste that 16-character password here.")
                else:
                    st.sidebar.error(f"SMTP failed: {msg[:140]}")

        if st.sidebar.button("Retry queued alerts", key="smtp_retry_queue_btn"):
            try:
                _process_notification_queue(max_items=25)
                st.sidebar.success("Queued alerts retried.")
            except Exception:
                st.sidebar.error("Queue retry failed. Check Observability logs.")

    telegram_enabled = st.sidebar.checkbox("Telegram alerts", False)
    telegram_token = st.sidebar.text_input("Telegram bot token", value=os.getenv("TELEGRAM_BOT_TOKEN", ""))
    telegram_chat_id = st.sidebar.text_input("Telegram chat ID", value=os.getenv("TELEGRAM_CHAT_ID", ""))

    alert_settings = {
        "email_enabled": bool(email_enabled and smtp_ready),
        "smtp_host": smtp_host,
        "smtp_port": smtp_port,
        "smtp_sender": smtp_sender_clean,
        "smtp_password": smtp_password_clean,
        "smtp_recipient": smtp_recipient_clean,
        "telegram_enabled": telegram_enabled,
        "telegram_token": telegram_token,
        "telegram_chat_id": telegram_chat_id,
    }

    try:
        import av
        from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

        from face_recognition_module import recognize_faces
        from yolo_realtime import process_frame
    except Exception as e:
        st.error(f"Motion module dependency error: {e}")
        st.stop()

    class VideoProcessor(VideoProcessorBase):
        def __init__(self, camera_id):
            self.last_alert_time = 0
            self.camera_id = camera_id
            self.frame_idx = 0
            self.last_output = None
            self.last_yolo_detections = []
            self.last_zone_state = {}

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            self.frame_idx += 1

            run_inference = (self.frame_idx % inference_step) == 0 or self.last_output is None
            t0 = time.perf_counter()
            if run_inference:
                result_img, _, yolo_detections = process_frame(img)
                self.last_output = result_img
                self.last_yolo_detections = yolo_detections
            else:
                result_img = self.last_output.copy()
                yolo_detections = self.last_yolo_detections
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            MOTION_STATS["frames"] += 1
            MOTION_STATS["total_ms"] += elapsed_ms
            CAMERA_HEALTH[self.camera_id] = {
                "last_seen": time.time(),
                "inference_ms": float(elapsed_ms),
                "fps": float(1000.0 / elapsed_ms) if elapsed_ms > 0 else 0.0,
            }

            faces = recognize_faces(img)
            tracked_people = list(faces)
            if not tracked_people:
                for det in yolo_detections:
                    if det.get("label") != "person":
                        continue
                    x1, y1, x2, y2 = det.get("bbox", (0, 0, 0, 0))
                    fw = max(0, x2 - x1)
                    fh = max(0, y2 - y1)
                    if fw < 16 or fh < 16:
                        continue
                    tracked_people.append((x1, y1, fw, fh, "Unknown", float(det.get("confidence", 0.0)) * 100.0))

            h, w, _ = result_img.shape
            margin_x = int(w * (zone_padding / 100.0))
            margin_y = int(h * (zone_padding / 100.0))
            zone_x1, zone_y1 = margin_x, margin_y
            zone_x2, zone_y2 = w - margin_x, h - margin_y

            if show_zone:
                cv2.rectangle(result_img, (zone_x1, zone_y1), (zone_x2, zone_y2), (0, 0, 255), 2)

            current_time = time.time()
            hour_now = datetime.datetime.now().hour
            is_night_mode = _is_night_hour(hour_now, night_start_hour, night_end_hour)

            for (x, y, fw, fh, name, conf) in tracked_people:
                cx = x + fw // 2
                cy = y + fh // 2
                grid_rows = 6
                grid_cols = 6
                gx = min(grid_cols - 1, max(0, int((cx / w) * grid_cols)))
                gy = min(grid_rows - 1, max(0, int((cy / h) * grid_rows)))
                key = (self.camera_id, gy, gx)
                CAMERA_HEATMAP[key] = CAMERA_HEATMAP.get(key, 0) + 1

                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(result_img, (x, y), (x + fw, y + fh), color, 2)
                cv2.putText(
                    result_img,
                    f"{name} ({conf:.1f})",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

                in_zone = zone_x1 < cx < zone_x2 and zone_y1 < cy < zone_y2
                person_key = name if name != "Unknown" else f"unknown-{cx // 80}-{cy // 80}"
                prev_in_zone = self.last_zone_state.get(person_key, False)
                self.last_zone_state[person_key] = in_zone

                if prev_in_zone != in_zone:
                    transition = "entry" if in_zone else "exit"
                    _record_event(
                        event=f"ZONE_{transition.upper()}",
                        camera_id=self.camera_id,
                        details=f"{name} {transition} on camera {self.camera_id}",
                        severity="Low" if name != "Unknown" else "Medium",
                        event_type="zone_transition",
                        zone_id=restricted_zone_name,
                        person_name=name,
                        person_id=person_key,
                    )

                if name != "Unknown":
                    prev = LAST_PERSON_SEEN.get(name)
                    LAST_PERSON_SEEN[name] = {"camera": self.camera_id, "ts": current_time}
                    if prev and prev["camera"] != self.camera_id and (current_time - prev["ts"]) < 120:
                        cross_key = f"{name}:{prev['camera']}->{self.camera_id}"
                        if current_time - LAST_CROSS_CAMERA_EVENT.get(cross_key, 0) > 30:
                            LAST_CROSS_CAMERA_EVENT[cross_key] = current_time
                            sev = _classify_alert_severity(False, in_zone, is_night_mode, "cross_camera_tracking")
                            _record_event(
                                event="CROSS_CAMERA_TRACK",
                                camera_id=self.camera_id,
                                details=f"{name} moved from camera {prev['camera']} to {self.camera_id}",
                                severity=sev,
                                event_type="cross_camera_tracking",
                                person_name=name,
                                person_id=name,
                                zone_id=restricted_zone_name,
                            )

                if in_zone and name == "Unknown" and current_time - self.last_alert_time > cooldown_secs:
                    self.last_alert_time = current_time
                    severity = _classify_alert_severity(True, True, is_night_mode, "intrusion")
                    snapshot_path = ""
                    if severity == "Critical":
                        try:
                            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                            snapshot_file = SNAPSHOT_DIR / f"cam{self.camera_id}_{int(current_time)}.jpg"
                            cv2.imwrite(str(snapshot_file), result_img)
                            snapshot_path = str(snapshot_file)
                        except Exception:
                            logger.exception("Failed to write snapshot")

                    alert_message = (
                        f"{severity} alert: Unknown person detected in {restricted_zone_name} "
                        f"on camera {self.camera_id} at {datetime.datetime.now().strftime('%H:%M:%S')}"
                    )
                    try:
                        _record_event(
                            event="INTRUSION",
                            camera_id=self.camera_id,
                            details="Unknown person in restricted zone",
                            severity=severity,
                            event_type="intrusion",
                            zone_id=restricted_zone_name,
                            person_name=name,
                            person_id=person_key,
                            snapshot_path=snapshot_path,
                            metadata_json=_safe_json_dumps(
                                {
                                    "night_mode": is_night_mode,
                                    "confidence": round(float(conf), 2),
                                    "zone": restricted_zone_name,
                                }
                            ),
                        )
                    except Exception:
                        pass

                    try:
                        _dispatch_alert(alert_message, alert_settings)
                    except Exception:
                        logger.exception("Alert dispatch failed")

            rule_context = {
                "motion_detected": len(tracked_people) > 0,
                "no_face_detected": len(faces) == 0,
                "energy_spike": False,
                "temperature": 0,
            }
            _evaluate_custom_rules(rule_context, camera_id=self.camera_id, zone_id=restricted_zone_name)

            return av.VideoFrame.from_ndarray(result_img, format="bgr24")

    if "motion_stream_running" not in st.session_state:
        st.session_state.motion_stream_running = False

    s1, s2 = st.columns([1, 1])
    if s1.button("Start Camera Streams", key="start_motion_streams", type="primary"):
        st.session_state.motion_stream_running = True
    if s2.button("Stop Camera Streams", key="stop_motion_streams"):
        st.session_state.motion_stream_running = False

    if st.session_state.motion_stream_running:
        for cam_index in range(1, num_cameras + 1):
            st.write(f"##### Camera Stream {cam_index}")
            webrtc_streamer(
                key=f"advanced-cctv-{cam_index}",
                video_processor_factory=lambda cam_id=cam_index: VideoProcessor(cam_id),
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
        st.success("CCTV streams are running.")
    else:
        st.info("Camera streams are paused. Click Start Camera Streams to begin live detection.")
    if CAMERA_HEALTH:
        st.write("### Multi-Camera Intelligence")
        now = time.time()
        rows = []
        for cam_id in sorted(CAMERA_HEALTH):
            health = CAMERA_HEALTH[cam_id]
            age = now - health.get("last_seen", 0)
            status = "Online" if age < 8 else "Lagging/Offline"
            rows.append(
                {
                    "camera": cam_id,
                    "status": status,
                    "fps": round(float(health.get("fps", 0.0)), 1),
                    "latency_ms": round(float(health.get("inference_ms", 0.0)), 1),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch")

        st.write("#### Activity Heatmap (6x6 grid)")
        selected_cam = st.selectbox("Heatmap camera", sorted(CAMERA_HEALTH.keys()), key="heatmap_cam")
        heat = [[0 for _ in range(6)] for _ in range(6)]
        for (cam, gy, gx), count in CAMERA_HEATMAP.items():
            if cam == selected_cam:
                heat[gy][gx] = count
        heat_df = pd.DataFrame(heat, columns=[f"X{c+1}" for c in range(6)])
        st.dataframe(heat_df, width="stretch")
    if MOTION_STATS["frames"] > 0:
        avg_ms = MOTION_STATS["total_ms"] / MOTION_STATS["frames"]
        est_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        p1, p2, p3 = st.columns(3)
        p1.metric("Processed Frames", int(MOTION_STATS["frames"]))
        p2.metric("Avg Inference Time", f"{avg_ms:.1f} ms")
        p3.metric("Estimated FPS", f"{est_fps:.1f}")

    st.write("### Detection Analytics")

    events_df = _load_detection_events()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Events", int(len(events_df)))
    c2.metric("Intrusions", int((events_df["event"].str.contains("INTRUSION", na=False)).sum()) if not events_df.empty else 0)
    c3.metric("Last Event", events_df["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S") if not events_df.empty else "N/A")
    if not events_df.empty and "severity" in events_df.columns:
        sev_counts = events_df["severity"].fillna("Low").value_counts()
        st.write(
            f"Severity mix -> Critical: {int(sev_counts.get('Critical', 0))}, "
            f"High: {int(sev_counts.get('High', 0))}, "
            f"Medium: {int(sev_counts.get('Medium', 0))}, "
            f"Low: {int(sev_counts.get('Low', 0))}"
        )

    if not events_df.empty:
        st.write("#### Events by Hour")
        by_hour = events_df.groupby("hour").size().reindex(range(24), fill_value=0)
        st.bar_chart(by_hour)

        st.write("#### Recent Events")
        st.dataframe(events_df.sort_values("timestamp", ascending=False).head(30), width="stretch")

        csv_data = events_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Event CSV", data=csv_data, file_name="detection_events.csv", mime="text/csv")

        report_bytes = _build_daily_pdf_report(events_df)
        if report_bytes is not None:
            st.download_button(
                "Download Daily PDF Report",
                data=report_bytes,
                file_name="daily_security_report.pdf",
                mime="application/pdf",
            )

    clear_col, _ = st.columns([1, 3])
    if clear_col.button("Clear Event Log"):
        _clear_event_logs()
        st.success("Event log cleared.")

# ---------------- EVENT INVESTIGATION ---------------- #
elif choice == "Event Investigation":
    _render_module_header(
        "Event Investigation Timeline",
        "Filter by date, camera, severity, and event type. Open incident details with snapshots.",
    )

    events_df = _load_detection_events()
    if events_df.empty:
        st.info("No events available yet.")
        st.stop()

    events_df = events_df.sort_values("timestamp", ascending=False)

    min_date = events_df["timestamp"].min().date()
    max_date = events_df["timestamp"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    cameras = sorted([int(c) for c in events_df["camera"].dropna().unique()])
    camera_filter = st.multiselect("Camera", cameras, default=cameras)
    severities = sorted([s for s in events_df.get("severity", pd.Series()).dropna().unique()])
    severity_filter = st.multiselect("Severity", severities, default=severities)
    types = sorted([t for t in events_df.get("event_type", pd.Series()).dropna().unique()])
    type_filter = st.multiselect("Event type", types, default=types)
    search_text = st.text_input("Search details/event text", value="").strip().lower()

    filtered = events_df.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt = datetime.datetime.combine(date_range[0], datetime.time.min)
        end_dt = datetime.datetime.combine(date_range[1], datetime.time.max)
        filtered = filtered[(filtered["timestamp"] >= start_dt) & (filtered["timestamp"] <= end_dt)]
    if camera_filter:
        filtered = filtered[filtered["camera"].isin(camera_filter) | filtered["camera"].isna()]
    if severity_filter and "severity" in filtered.columns:
        filtered = filtered[filtered["severity"].isin(severity_filter)]
    if type_filter and "event_type" in filtered.columns:
        filtered = filtered[filtered["event_type"].isin(type_filter)]
    if search_text:
        filtered = filtered[
            filtered["event"].astype(str).str.lower().str.contains(search_text, na=False)
            | filtered["details"].astype(str).str.lower().str.contains(search_text, na=False)
        ]

    st.write(f"Timeline events: {len(filtered)}")
    st.dataframe(
        filtered[
            [
                "id",
                "timestamp",
                "event",
                "camera",
                "severity",
                "event_type",
                "zone_id",
                "person_name",
                "details",
            ]
        ].head(200),
        width="stretch",
    )

    selected_index = st.number_input("Open event row", min_value=0, max_value=max(len(filtered) - 1, 0), value=0, step=1)
    if len(filtered) > 0:
        row = filtered.iloc[int(selected_index)]
        st.write("### Event Details")
        st.write(f"Timestamp: {row.get('timestamp')}")
        st.write(f"Event: {row.get('event')}")
        st.write(f"Severity: {row.get('severity', 'Low')}")
        st.write(f"Camera: {row.get('camera')}")
        st.write(f"Type: {row.get('event_type', '')}")
        st.write(f"Zone: {row.get('zone_id', '')}")
        st.write(f"Person: {row.get('person_name', '')}")
        st.write(f"Details: {row.get('details', '')}")
        snap = str(row.get("snapshot_path", "") or "")
        if snap and os.path.exists(snap):
            st.image(snap, caption="Snapshot preview", use_container_width=True)

        if current_role == "Admin":
            st.write("### Admin Actions")
            if st.button("Soft Delete This Event", key=f"soft_delete_event_{int(row.get('id', 0))}"):
                ok, msg = _soft_delete_event(int(row.get("id", 0)), st.session_state.auth_user)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

# ---------------- RULES ENGINE ---------------- #
elif choice == "Rules Engine":
    _render_module_header(
        "Custom Alert Rules Engine",
        "Define IF rules for motion, environment, and energy signals. Rules run continuously with cooldown.",
    )

    if current_role not in {"Admin", "Operator"}:
        st.error("Your role is read-only for rules configuration.")
        st.stop()

    st.write("Examples: motion_detected and no_face_detected | temperature > 40 | energy_spike")
    with st.form("new_rule_form"):
        rule_name = st.text_input("Rule name")
        rule_expr = st.text_input("Expression")
        rule_severity = st.selectbox("Severity", ["Low", "Medium", "High", "Critical"])
        rule_event_type = st.selectbox("Event category", ["security", "environment", "energy", "maintenance"])
        rule_cooldown = st.number_input("Cooldown (seconds)", min_value=30, max_value=3600, value=300, step=30)
        add_rule_btn = st.form_submit_button("Add Rule")

    if add_rule_btn:
        if not rule_name.strip() or not rule_expr.strip():
            st.error("Rule name and expression are required.")
        else:
            _save_rule(rule_name, rule_expr, rule_severity, rule_event_type, rule_cooldown)
            st.success("Rule added successfully.")

    rules_df = _load_rules()
    if not rules_df.empty:
        st.dataframe(rules_df, width="stretch")

# ---------------- ENVIRONMENT MONITOR ---------------- #
elif choice == "Environmental Monitoring":
    _render_module_header(
        "Environmental Monitoring",
        "Track climate signals, detect anomalies, and monitor threshold risks.",
    )
    uploaded = st.file_uploader("Upload CSV", type="csv", key="env_monitor")

    temp_max = st.sidebar.slider("Temperature alert threshold", 20, 60, 35)
    humidity_max = st.sidebar.slider("Humidity alert threshold", 30, 100, 75)
    air_quality_max = st.sidebar.slider("Air quality alert threshold", 30, 300, 120)

    if uploaded:
        try:
            df = load_environment_data(uploaded).dropna()
            st.dataframe(df.head(20), width="stretch")
        except Exception as e:
            st.error(f"Failed to load uploaded file: {e}")
            df = None

        if df is not None:
            if st.button("Run Monitor"):
                try:
                    metrics = run_monitor(df)
                    st.write("Metrics:", metrics)
                except Exception as e:
                    st.error(f"Monitoring failed: {e}")

            if st.button("Detect Anomalies"):
                try:
                    anomalies = detect_anomalies(df)
                    st.dataframe(anomalies, width="stretch")
                    rate = len(anomalies) / len(df) if len(df) else 0
                    st.write(f"Anomaly rate: {rate:.2%}")

                    if not anomalies.empty:
                        st.download_button(
                            "Download Anomalies CSV",
                            anomalies.to_csv(index=False).encode("utf-8"),
                            file_name="environment_anomalies.csv",
                            mime="text/csv",
                        )
                except Exception as e:
                    st.error(f"Anomaly detection failed: {e}")

            latest = df.sort_values("timestamp").iloc[-1]
            alerts = _environment_alerts(latest, temp_max, humidity_max, air_quality_max)
            st.write("#### Threshold Alerts")
            if alerts:
                for msg in alerts:
                    st.warning(msg)
            else:
                st.success("All environment values are within thresholds.")

            rule_context = {
                "temperature": float(latest.get("temperature", 0)),
                "humidity": float(latest.get("humidity", 0)),
                "energy_spike": False,
                "motion_detected": False,
                "no_face_detected": False,
            }
            triggered = _evaluate_custom_rules(rule_context, camera_id=None, zone_id="environment")
            if triggered:
                st.write("#### Rule Engine Alerts")
                for item in triggered:
                    st.error(f"[{item['severity']}] {item['name']}: {item['details']}")

    else:
        st.write("Using default dataset.")
        if st.button("Show default monitor"):
            try:
                metrics = run_monitor()
                st.write("Metrics:", metrics)
            except Exception as e:
                st.error(f"Default monitoring failed: {e}")

# ---------------- REAL TIME ENVIRONMENT ---------------- #
elif choice == "Real-Time Environment":
    _render_module_header(
        "Real-Time Environmental Analytics",
        "Live metrics for temperature, humidity, CO2, and energy usage.",
    )
    st.caption("Use Refresh now to reload the latest values from your data source.")

    uploaded = st.file_uploader("Live feed CSV (optional)", type="csv", key="env_realtime")
    source = uploaded if uploaded is not None else "datasets/environment.csv"

    if st.button("Refresh now"):
        st.rerun()

    try:
        df = load_environment_data(source)
        df = preprocess_environment(df)
    except Exception as e:
        st.error(f"Failed to load environment data: {e}")
        df = None

    if df is not None and not df.empty:
        df = df.sort_values("timestamp")
        latest = df.iloc[-1]

        col1, col2, col3, col4 = st.columns(4)
        if "temperature" in df.columns:
            col1.metric("Temperature (C)", f"{latest['temperature']:.1f}")
        if "humidity" in df.columns:
            col2.metric("Humidity (%)", f"{latest['humidity']:.1f}")
        if "co2" in df.columns:
            col3.metric("CO2 (ppm)", f"{latest['co2']:.0f}")
        if "energy_usage" in df.columns:
            col4.metric("Energy (kWh)", f"{latest['energy_usage']:.2f}")

        st.line_chart(df.set_index("timestamp"))

# ---------------- ENERGY PREDICTION ---------------- #
elif choice == "Energy Prediction":
    _render_module_header(
        "Energy Prediction",
        "Forecast future energy demand with interactive model controls.",
    )
    uploaded = st.file_uploader("Upload CSV", type="csv", key="energy")

    algorithm = st.selectbox("Model", ["linear", "random_forest"])
    horizon_hours = st.slider("Forecast horizon (hours)", 6, 72, 24, 6)

    source = uploaded if uploaded is not None else "datasets/energy.csv"
    try:
        raw_df = load_energy_data(source).dropna()
        df = preprocess_energy(raw_df)
        st.dataframe(df.head(20), width="stretch")
    except Exception as e:
        st.error(f"Energy data load failed: {e}")
        df = None

    if df is not None and st.button("Run Prediction"):
        try:
            model, score = train_energy_model(df, algorithm=algorithm)
            future_hours = list(range(horizon_hours))
            preds = predict_future(model, future_hours)

            st.metric("Model score (R2)", f"{score:.2f}")

            forecast_df = pd.DataFrame({"hour": future_hours, "predicted_energy_usage": preds})
            st.write("#### Forecast")
            st.line_chart(forecast_df.set_index("hour"))
            st.dataframe(forecast_df, width="stretch")
            st.download_button(
                "Download Forecast CSV",
                forecast_df.to_csv(index=False).encode("utf-8"),
                file_name="energy_forecast.csv",
                mime="text/csv",
            )

            threshold = float(df["energy_usage"].mean() * 1.25) if "energy_usage" in df.columns else 0
            max_pred = float(max(preds)) if len(preds) else 0
            rule_context = {
                "temperature": 0,
                "humidity": 0,
                "motion_detected": False,
                "no_face_detected": False,
                "energy_spike": max_pred > threshold,
            }
            triggered = _evaluate_custom_rules(rule_context, camera_id=None, zone_id="energy")
            if triggered:
                st.write("#### Rule Engine Alerts")
                for item in triggered:
                    st.warning(f"[{item['severity']}] {item['name']}: {item['details']}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ---------------- PREDICTIVE MAINTENANCE ---------------- #
elif choice == "Predictive Maintenance":
    _render_module_header(
        "Predictive Maintenance",
        "Train failure models and run what-if simulations for machine health.",
    )
    uploaded = st.file_uploader("Upload CSV", type="csv", key="maintenance")
    algorithm = st.selectbox("Model", ["decision_tree", "logistic_regression"])

    source = uploaded if uploaded is not None else "datasets/machine_sensor.csv"

    try:
        raw_df = load_sensor_data(source)
        df = preprocess_maintenance(raw_df)
        st.dataframe(df.head(20), width="stretch")
    except Exception as e:
        st.error(f"Sensor data load failed: {e}")
        df = None

    if df is not None and st.button("Train Model"):
        try:
            model, score = train_maintenance_model(df, algorithm=algorithm)
            st.metric("Accuracy", f"{score:.2%}")

            st.write("#### Failure Distribution")
            fail_counts = df["failure"].value_counts().sort_index()
            st.bar_chart(fail_counts)

            st.write("#### What-If Simulator")
            sim_col1, sim_col2 = st.columns(2)
            vib = sim_col1.number_input("Vibration", min_value=0.0, value=float(df["vibration"].median()))
            temp = sim_col2.number_input("Temperature", min_value=0.0, value=float(df["temperature"].median()))

            if st.button("Simulate Failure Risk"):
                pred = detect_failure(model, vib, temp)
                if int(pred) == 1:
                    st.error("Predicted status: FAILURE RISK")
                else:
                    st.success("Predicted status: NORMAL")
        except Exception as e:
            st.error(f"Maintenance modeling failed: {e}")

# ---------------- AI ASSISTANT ---------------- #
elif choice == "AI Assistant":
    _render_module_header(
        "AI Assistant",
        "Ask natural-language questions about uploaded datasets and receive insights.",
    )
    st.caption("Ask natural-language questions about your uploaded dataset.")

    uploaded = st.file_uploader("Upload CSV", type="csv", key="assistant")
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            st.dataframe(df.head(20), width="stretch")
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            st.stop()

        question = st.text_input("Ask your question")
        if question:
            response = ai_assistant.analyze_query(df, question)
            st.write(response)