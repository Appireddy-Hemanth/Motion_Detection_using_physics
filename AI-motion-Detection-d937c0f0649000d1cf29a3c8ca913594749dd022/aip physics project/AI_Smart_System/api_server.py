"""FastAPI integration layer for external systems (mobile, IoT, dashboards)."""

import importlib
import os
import time
from typing import Dict

from db_runtime import fetch_all, fetch_one

_fastapi = importlib.util.find_spec("fastapi")
if _fastapi is None:
    raise RuntimeError("fastapi package is required to run api_server.py")

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

if importlib.util.find_spec("jwt") is None:
    raise RuntimeError("pyjwt package is required for api_server.py")

jwt = importlib.import_module("jwt")

app = FastAPI(title="AI Smart System API", version="2.0.0")

JWT_SECRET = os.getenv("API_JWT_SECRET", "change-api-jwt-secret")
JWT_ALGO = os.getenv("API_JWT_ALGO", "HS256")
API_KEYS = [k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()]
RATE_WINDOW = int(os.getenv("API_RATE_LIMIT_WINDOW_SECONDS", "60"))
RATE_MAX = int(os.getenv("API_RATE_LIMIT_MAX_REQUESTS", "120"))

_bearer = HTTPBearer(auto_error=False)
_rate_state: Dict[str, list] = {}


def _rate_limit(identity: str):
    now = time.time()
    bucket = _rate_state.get(identity, [])
    start = now - RATE_WINDOW
    bucket = [t for t in bucket if t >= start]
    if len(bucket) >= RATE_MAX:
        raise HTTPException(status_code=429, detail="API rate limit exceeded")
    bucket.append(now)
    _rate_state[identity] = bucket


def _decode_jwt(token: str):
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid JWT token")


def _resolve_auth(
    creds: HTTPAuthorizationCredentials = Depends(_bearer),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    if x_api_key and x_api_key in API_KEYS:
        identity = f"api_key:{x_api_key[:4]}"
        _rate_limit(identity)
        return {"sub": identity, "role": "Admin", "auth_type": "api_key"}

    if creds and creds.scheme.lower() == "bearer":
        payload = _decode_jwt(creds.credentials)
        role = str(payload.get("role", "Viewer"))
        sub = str(payload.get("sub", "jwt-user"))
        _rate_limit(f"jwt:{sub}")
        return {"sub": sub, "role": role, "auth_type": "jwt"}

    raise HTTPException(status_code=401, detail="Missing API credentials")


def _require_role(auth_ctx: dict, allowed_roles):
    role = str(auth_ctx.get("role", "Viewer")).title()
    if role not in allowed_roles:
        raise HTTPException(status_code=403, detail="Insufficient permissions")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/auth/token")
def issue_demo_token(username: str = "api-user", role: str = "Viewer", x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    if not x_api_key or x_api_key not in API_KEYS:
        raise HTTPException(status_code=401, detail="Valid X-API-Key required")
    payload = {"sub": username, "role": role, "iat": int(time.time()), "exp": int(time.time()) + 3600}
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGO)
    return {"token": token, "expires_in": 3600}


@app.get("/events/recent")
def recent_events(limit: int = 50, auth_ctx: dict = Depends(_resolve_auth)):
    _require_role(auth_ctx, {"Admin", "Operator", "Viewer"})
    limit = max(1, min(int(limit), 500))
    rows = fetch_all(
        """
        SELECT id, timestamp, event, camera_id, severity, event_type, details
        FROM event_log
        WHERE COALESCE(is_deleted,0)=0
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        (limit,),
    )
    return {"count": len(rows), "items": rows}


@app.get("/metrics/overview")
def metrics_overview(auth_ctx: dict = Depends(_resolve_auth)):
    _require_role(auth_ctx, {"Admin", "Operator"})
    queue_depth = fetch_one("SELECT COUNT(*) FROM notification_queue WHERE status IN ('queued','retry')")[0]
    failed_notifications = fetch_one("SELECT COUNT(*) FROM notification_queue WHERE status='failed'")[0]
    intrusions_24h = fetch_one(
        "SELECT COUNT(*) FROM event_log WHERE COALESCE(is_deleted,0)=0 AND event='INTRUSION' AND timestamp >= datetime('now','-1 day')"
    )[0]
    auth_fail_24h = fetch_one(
        "SELECT COUNT(*) FROM audit_log WHERE action='login_failed' AND timestamp >= datetime('now','-1 day')"
    )[0]
    return {
        "queue_depth": int(queue_depth or 0),
        "failed_notifications": int(failed_notifications or 0),
        "intrusions_24h": int(intrusions_24h or 0),
        "auth_fail_24h": int(auth_fail_24h or 0),
    }


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            rows = fetch_all(
                """
                SELECT id, timestamp, event, severity, camera_id
                FROM event_log
                WHERE COALESCE(is_deleted,0)=0
                ORDER BY timestamp DESC
                LIMIT 5
                """
            )
            queue_depth = fetch_one("SELECT COUNT(*) FROM notification_queue WHERE status IN ('queued','retry')")[0]
            await websocket.send_json({
                "ts": int(time.time()),
                "queue_depth": int(queue_depth or 0),
                "recent_events": rows,
            })
            await __import__("asyncio").sleep(2)
    except WebSocketDisconnect:
        return
