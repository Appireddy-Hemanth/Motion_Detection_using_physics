# AI Powered Smart Monitoring System for Motion, Environment & Energy

This Python application demonstrates real-world AI solutions for motion detection, environmental monitoring, energy prediction, and predictive maintenance. It uses OpenCV, scikit-learn, Streamlit and other libraries to provide a simple dashboard interface.

## Folder Structure

```
AI_Smart_System/
│
├── motion_detection.py
├── environment_monitor.py
├── energy_prediction.py
├── predictive_maintenance.py
├── app.py
├── datasets/
│   ├── environment.csv
│   ├── energy.csv
│   └── machine_sensor.csv
└── requirements.txt
```

## Installation

1. Clone or download the repository.
2. Navigate to the `AI_Smart_System` directory.
3. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   source venv/bin/activate # macOS/Linux
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

## Module Descriptions

### 1. Motion Detection Module
- Uses OpenCV to capture webcam video.
- Detects moving objects by frame differencing.
- Draws bounding boxes around motion, prints status and saves timestamps.
- When run from the Streamlit UI, the webcam loop now executes in a
  background thread so you can switch to other modules while the camera is
  running.  Results (frames/events/accuracy) are displayed once the window is
  closed.
- Stop the camera by pressing `q` or `s` inside the window or by closing it.
- Real-world use: security and smart surveillance.

### 2. Environmental Monitoring Module
- Loads environmental dataset (`environment.csv`).
  - The loader now automatically handles a variety of air-quality column names
    (e.g. `air_quality_index`, `AQI`, `Air Quality`) and will even compute a
    proxy column from pollutant metrics like `pm2_5`/`pm10` if necessary.
- All date/timestamp columns are parsed with `format="mixed"` and
    `errors="coerce"`, so you may upload files that use differing
    datetime styles (e.g. `2026-01-01 00:00`, `01/01/2026 00:00`,
    `2026/01/01T00:00Z`).  Unparseable rows are dropped and a warning printed.
- Preprocesses data and plots temperature, humidity, and air quality.
- Uses Isolation Forest to flag anomalies.
- Applications include climate monitoring and air pollution tracking.

### 3. Smart Energy Prediction Module
- Loads energy usage data (`energy.csv`).
- Trains a linear regression or random forest model on hour-of-day.
- Predicts future energy consumption and plots historical usage.
- Reports a model score (R²) which is displayed as an accuracy-like metric in
  the Streamlit UI.
- Useful for energy forecasting in smart buildings.

### 4. Predictive Maintenance Module
- Loads sensor data (`machine_sensor.csv`) containing vibration and temperature readings.
- Trains a decision tree or logistic regression model to predict failures.
- Reports model accuracy on a held-out test set; this accuracy is shown in the
  Streamlit dashboard after training.
- Detects abnormal machine behavior to warn of possible failures.
- Applicable to industrial equipment and turbines.

### 5. User Interface
- The `app.py` file uses Streamlit to present a simple dashboard.
- Users can upload their own CSV files or use the default datasets.
  - When uploading, make sure the data contains a timestamp/date column and
    either an `air_quality` column or one of the recognised variants; if your
    file uses a different name just rename it or rely on the loader's
    auto‑renaming logic.  The timestamp column can be in almost any
    reasonable format—the system will convert or drop problematic rows and
    report them in the server log.
- Each module can be executed from the sidebar.
- After running a module, an accuracy/performance metric is displayed
  (motion detection shows detection rate; monitoring shows non‑anomaly
  accuracy; energy prediction shows R² score; maintenance shows classifier
  accuracy).

### 6. Smart AI Alert System (Context-Aware)
- Intrusion alerts now include contextual severity: `Low`, `Medium`, `High`, `Critical`.
- Severity is automatically classified using:
  - known vs unknown person
  - restricted zone state
  - night-mode time window
- Critical intrusion events can store a snapshot image for investigation.

### 7. Multi-Camera Intelligence
- Real-time camera health panel shows online/offline status, FPS, and latency.
- Activity heatmap (6x6 grid) is generated per camera.
- Cross-camera tracking events are logged when the same known person appears on different cameras in a short interval.

### 8. Event Investigation System
- New `Event Investigation` module provides timeline-style analysis.
- Filters include date range, camera, severity, event type, and text search.
- Click/open a selected row to inspect full event details.
- If available, event snapshot preview is shown in the detail panel.

### 9. Custom Alert Rules Engine
- New `Rules Engine` module enables configurable IF logic.
- Default starter rules are auto-seeded:
  - `motion_detected and no_face_detected`
  - `temperature > 40`
  - `energy_spike`
- Rules support severity, event category, and cooldown.
- Rule triggers are logged to the event database as `rule_engine` events.

### 10. Role-Based Access Control
- User accounts now include roles: `Admin`, `Operator`, `Viewer`.
- Sidebar modules are filtered by role.
- `Rules Engine` management is restricted to Admin/Operator.

### 11. Unified Operations Dashboard
- Home dashboard now includes unified AI KPIs:
  - total alerts today
  - active cameras
  - environment status
  - energy trend and baseline AI prediction summary

### 12. Security and Reliability Upgrades
- Real 2FA login flow using TOTP verification for Admin/security-enabled users.
- Password reset token flow (request token + reset with expiry).
- Login rate-limiting in addition to account lockout controls.
- Soft-delete support for users and events with restore actions.
- Audit logging with structured before/after details for sensitive operations.

### 13. Notification Delivery Tracking
- Alerts are queued with retry logic and delivery status tracking.
- Notification log records include channel, severity, status (`sent`, `retry`, `failed`), and error details.

### 14. Admin Operations Controls
- Admin Control Center includes:
  - role-permission matrix controls
  - module feature toggles
  - audit and notification log viewers
  - DB backup export and one-click DB restore
  - deleted user/event recovery tools

### 15. Production Configuration Profile
Use `.env.example` as the baseline and configure at minimum:
- `APP_SECRET_KEY`
- `AUTH_RATE_LIMIT_WINDOW_SECONDS`
- `AUTH_RATE_LIMIT_MAX_ATTEMPTS`
- `PASSWORD_RESET_TOKEN_TTL_MINUTES`
- SMTP/Telegram settings if external notifications are required

Production guidance:
- Keep secrets in environment variables, never hardcode credentials.
- Run behind HTTPS reverse proxy and restrict external DB file access.
- Rotate SMTP/API secrets and enforce secure admin passwords.

## Deployment for Real-World Realtime Use
- Follow `DEPLOYMENT.md` for production setup, hardening, and scaling recommendations.

## Next-Scale Components Added
- `Observability` module in Streamlit for queue/auth/camera metrics.
- `api_server.py` for integration endpoints (`/health`, `/events/recent`, `/metrics/overview`).
- `worker.py` for background queue processing scaffold.
- `db_migrate_to_postgres.py` for one-time SQLite to PostgreSQL data migration.

## Secure API + Worker Improvements
- API now supports JWT or API key based access with role checks and request rate limits.
- WebSocket endpoint (`/ws/stream`) provides realtime metrics/events stream.
- Worker now performs real channel delivery attempts with persistent retry backoff (`queued/retry/sent/failed`).
- `db_runtime.py` introduces runtime DB abstraction for service components with SQLite/PostgreSQL selection.

## Visualization
- Each module generates plots using Matplotlib which are displayed via Streamlit.
- Motion detection shows real-time video with overlays.

## Datasets
- Example CSV files are provided in the `datasets/` folder with synthetic data to illustrate the functionality.
  The loaders tolerate mixed datetime formats and will indicate if any
  entries were dropped during parsing.

## Running Individual Modules
You can also run each Python script directly from the command line:
```bash
python motion_detection.py
python environment_monitor.py
python energy_prediction.py
python predictive_maintenance.py
```

## Notes
- For motion detection the script will open a window; press `q` to quit.
- Customize models or datasets as needed for real applications.

---

This application demonstrates how AI techniques can be combined into a smart monitoring system for smart cities, energy systems, and environmental monitoring.
