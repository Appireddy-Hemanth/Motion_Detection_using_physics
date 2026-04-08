"""Background worker for real queue delivery and retry backoff."""

import datetime
import json
import os
import smtplib
import time
from email.message import EmailMessage

import requests

from db_runtime import execute, fetch_all

POLL_SECONDS = int(os.getenv("WORKER_POLL_SECONDS", "5"))
MAX_ITEMS = int(os.getenv("WORKER_BATCH_SIZE", "20"))


def _send_email(message, payload):
    sender = payload.get("smtp_sender", "")
    password = payload.get("smtp_password", "")
    recipient = payload.get("smtp_recipient", "")
    host = payload.get("smtp_host", "smtp.gmail.com")
    port = int(payload.get("smtp_port", 587))
    if not sender or not password or not recipient:
        raise RuntimeError("Incomplete SMTP configuration")

    msg = EmailMessage()
    msg["Subject"] = "AI Smart System Notification"
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(message)

    with smtplib.SMTP(host, port, timeout=8) as server:
        server.starttls()
        server.login(sender, password)
        server.send_message(msg)


def _send_telegram(message, payload):
    token = payload.get("telegram_token", "")
    chat_id = payload.get("telegram_chat_id", "")
    if not token or not chat_id:
        raise RuntimeError("Incomplete Telegram configuration")
    requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat_id, "text": message}, timeout=8)


def _log_notification(kind, channel, message, severity, status, last_error=""):
    execute(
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


def process_notification_queue_once(max_items=MAX_ITEMS):
    rows = fetch_all(
        """
        SELECT id, kind, channel, message, severity, payload_json, retry_count, max_retries
        FROM notification_queue
        WHERE status IN ('queued','retry')
          AND (next_retry_at IS NULL OR next_retry_at <= ?)
        ORDER BY id ASC
        LIMIT ?
        """,
        (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), int(max_items)),
    )

    processed = 0
    for row in rows:
        notif_id = int(row["id"])
        kind = row.get("kind", "alert")
        channel = row.get("channel", "in_app")
        message = row.get("message", "")
        severity = row.get("severity", "Low")
        retry_count = int(row.get("retry_count", 0) or 0)
        max_retries = int(row.get("max_retries", 3) or 3)
        payload = {}
        try:
            payload = json.loads(row.get("payload_json") or "{}")
        except Exception:
            payload = {}

        try:
            if channel == "email":
                _send_email(message, payload)
            elif channel == "telegram":
                _send_telegram(message, payload)

            execute("UPDATE notification_queue SET status='sent', last_error=NULL WHERE id = ?", (notif_id,))
            _log_notification(kind, channel, message, severity, status="sent")
            processed += 1
        except Exception as exc:
            next_count = retry_count + 1
            if next_count <= max_retries:
                delay_seconds = 2 ** min(next_count + 1, 6)
                next_at = (datetime.datetime.now() + datetime.timedelta(seconds=delay_seconds)).strftime("%Y-%m-%d %H:%M:%S")
                execute(
                    """
                    UPDATE notification_queue
                    SET status='retry', retry_count=?, next_retry_at=?, last_error=?
                    WHERE id=?
                    """,
                    (next_count, next_at, str(exc)[:500], notif_id),
                )
                _log_notification(kind, channel, message, severity, status="retry", last_error=str(exc)[:200])
            else:
                execute(
                    "UPDATE notification_queue SET status='failed', retry_count=?, last_error=? WHERE id=?",
                    (next_count, str(exc)[:500], notif_id),
                )
                _log_notification(kind, channel, message, severity, status="failed", last_error=str(exc)[:200])
            processed += 1
    return processed


def run_forever():
    print("Worker started. Poll seconds:", POLL_SECONDS)
    while True:
        changed = process_notification_queue_once()
        if changed:
            print(f"Processed {changed} queued notification(s)")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    run_forever()
