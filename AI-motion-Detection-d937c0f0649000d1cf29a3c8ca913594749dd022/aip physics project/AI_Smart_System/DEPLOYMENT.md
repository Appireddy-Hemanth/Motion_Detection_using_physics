# Production Deployment Guide (Realtime-Ready)

This project is now feature-rich for security, admin, and analytics. To run reliably in the real world, deploy it with production infrastructure.

## 1. Core Runtime Strategy

1. Run Streamlit app on a server VM/container.
2. Place Nginx reverse proxy in front with HTTPS.
3. Restrict direct app port access to localhost/private network.
4. Enable firewall + fail2ban style protections.

## 2. Environment Variables

Use `.env` values derived from `.env.example` and set at least:

- `PRODUCTION_MODE=1`
- `APP_SECRET_KEY=<long-random-secret>`
- `AUTH_MAX_ATTEMPTS=5`
- `AUTH_LOCKOUT_MINUTES=15`
- `AUTH_RATE_LIMIT_WINDOW_SECONDS=60`
- `AUTH_RATE_LIMIT_MAX_ATTEMPTS=10`
- `PASSWORD_RESET_TOKEN_TTL_MINUTES=30`
- `OTP_TIME_STEP_SECONDS=30`
- `OTP_DIGITS=6`
- `NOTIFICATION_MAX_RETRIES=3`
- SMTP/Telegram variables if using external notification channels

## 3. Start Command

```powershell
cd "AI_Smart_System"
python -m streamlit run app.py --server.headless true --server.port 8501
```

## 4. Nginx Reverse Proxy (Example)

- TLS certificate via Let's Encrypt.
- Proxy pass to `http://127.0.0.1:8501`.
- Add request size/time limits.

## 5. Data and Backup

1. Keep `events.db` on persistent disk.
2. Schedule nightly DB backups.
3. Use built-in Admin backup/export and one-click restore only for controlled operations.

## 6. Realtime Operations Checklist

1. Use stable network and dedicated compute resources.
2. Monitor CPU/RAM/disk usage and camera FPS.
3. Verify notification queue status (`sent/retry/failed`) daily.
4. Review audit logs for privileged actions.
5. Keep model/data files in predictable paths.

## 7. Security Checklist

1. Enforce 2FA for Admin in Admin Control Center.
2. Rotate admin and SMTP/API credentials regularly.
3. Disable unused modules for least-privilege operation.
4. Keep Python dependencies updated and patched.
5. Run behind HTTPS only in public deployment.

## 8. Scaling Notes

For larger real-world workloads:

1. Move from SQLite to PostgreSQL for concurrent writes.
2. Use message broker/worker (Redis + Celery/RQ) for async tasks.
3. Split camera processing into dedicated services.
4. Add centralized logging/metrics dashboards.
