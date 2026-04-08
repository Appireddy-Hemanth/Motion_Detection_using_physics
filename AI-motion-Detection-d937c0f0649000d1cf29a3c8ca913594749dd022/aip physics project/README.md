# AI Powered Smart Monitoring System

This project is a complete AI monitoring platform that combines:
- Motion and intrusion detection (with YOLO + face recognition support)
- Environmental anomaly monitoring
- Energy usage forecasting
- Predictive maintenance
- Authentication, event logging, alerting, and report export in one Streamlit dashboard

The main application is inside AI_Smart_System and is started by Streamlit.

## 1. Project Structure

```text
/aip physics project
├── README.md
├── requirements.txt                    # Redirects to AI_Smart_System requirements
└── AI_Smart_System
    ├── app.py                          # Main Streamlit dashboard entry point
    ├── environment_monitor.py          # Environment pipeline
    ├── energy_prediction.py            # Energy forecasting pipeline
    ├── predictive_maintenance.py       # Maintenance model pipeline
    ├── motion_detection.py             # Classic motion detection script
    ├── yolo_realtime.py                # YOLO realtime helper
    ├── face_recognition_module.py      # Face recognition helper
    ├── ai_assistant.py                 # Rule-based assistant responses
    ├── alert.py                        # Alert helper logic
    ├── datasets/                       # Sample CSV datasets
    ├── .env.example                    # Config template
    ├── requirements.txt                # Full dependency list
    ├── test_*.py                       # Unit, performance, and E2E tests
    └── .github/workflows/ci.yml        # CI pipeline for pytest + E2E
```

## 2. How the Project Works (Inside)

### High-level flow
1. Streamlit loads app.py.
2. Environment variables are loaded (if .env is present).
3. SQLite is initialized for users and event logging.
4. User signs in (or registers) from the UI.
5. User selects a module from sidebar (Motion, Environment, Energy, Maintenance, etc.).
6. Selected module loads data, runs model/pipeline, shows charts/metrics.
7. Events can be exported as CSV/PDF, and alerts can be sent (Email/Telegram).

### Core runtime components
- UI and orchestration: app.py
- Data + ML module logic:
  - Environment: isolation forest anomaly detection
  - Energy: regression-based prediction
  - Maintenance: classifier-based failure prediction
  - Motion: video frame processing + intrusion event logging
- Persistence:
  - events.db: users and event logs
  - detection_log.txt: legacy event fallback log
- Reports:
  - CSV export from event tables
  - PDF daily report generation for security events

### Security and auth behavior
- Passwords are hashed (bcrypt).
- Lockout is applied after repeated failed logins.
- Lockout settings come from env values:
  - AUTH_MAX_ATTEMPTS
  - AUTH_LOCKOUT_MINUTES

### Health checks
Home dashboard runs startup checks for:
- Database availability
- Model file availability (for YOLO)
- Dataset availability

## 3. Prerequisites

- OS: Windows/macOS/Linux
- Python: 3.13 recommended

Important: this project should run with Python 3.13 virtual environment. A 3.15 alpha environment can break dependency installs.

## 4. Setup and Installation

Run from project root (folder containing this README):

```powershell
cd "c:\Users\User\Downloads\AI-motion-Detection\AI-motion-Detection-d937c0f0649000d1cf29a3c8ca913594749dd022\aip physics project"
```

Create and activate virtual environment (Python 3.13):

```powershell
py -3.13 -m venv .venv313
.\.venv313\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

Optional env config:

```powershell
copy AI_Smart_System\.env.example AI_Smart_System\.env
```

Then edit .env values if you need custom DB path, lockout policy, SMTP, or Telegram alerts.

## 5. How to Run the Project

From root:

```powershell
.\.venv313\Scripts\python.exe -m streamlit run "AI_Smart_System\app.py" --server.headless true --server.port 8501
```

Open in browser:
- http://localhost:8501

Alternative (inside module folder):

```powershell
cd AI_Smart_System
..\.venv313\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8501
```

## 6. How to Use the Dashboard

1. Click Sign in.
2. Register a user (first time) or login.
3. Use sidebar Select Module.

Available modules:
- Home: system overview + health status
- Motion Detection: realtime CCTV/motion analytics, event logging, CSV/PDF download
- Environmental Monitoring: anomaly detection and threshold alerts
- Real-Time Environment: live-style environment metrics workflow
- Energy Prediction: model score and usage forecast
- Predictive Maintenance: failure risk estimation from sensor data
- AI Assistant: assistant responses for user prompts

### Motion Detection Sidebar Settings (How It Works)

In Motion Detection, these controls tune detection behavior in realtime:

- Alert cooldown (seconds) [3-30]
  - Prevents repeated intrusion alerts from firing too fast.
  - An unknown-person alert is triggered only if enough time has passed since the last alert on that stream.

- Security zone size [20-45]
  - Controls the restricted inner zone used for intrusion checks.
  - The value is used as frame padding percentage to define the protected zone boundary.

- Restricted zone profile
  - Labels the zone in logs and alerts (for example: Server Room, Data Lab, Main Vault).
  - Useful for investigation timeline and audit context.

- Night mode start/end (hour) [0-23]
  - Defines the night window used by severity logic.
  - Alerts and event severity are raised differently when detections happen during configured night hours.

- Number of camera streams [1-3]
  - Runs multiple camera pipelines in parallel UI slots.
  - Each stream can produce events, timeline entries, and cross-camera context.

- Inference every N frame(s) [1-5]
  - Runs YOLO/face inference every Nth frame.
  - Lower values increase detection responsiveness; higher values reduce compute load.

### Alert Channels (SMTP and Telegram)

These fields configure outgoing notifications for detected incidents:

- SMTP host / SMTP port
  - Mail server endpoint used for email delivery (default host is smtp.gmail.com, usually port 587 for TLS).

- SMTP sender / SMTP password / SMTP recipient
  - Sender account credentials and destination email.
  - If these are valid, the system can send intrusion notifications by email.

- Telegram bot token / Telegram chat ID
  - Bot API token and target chat/channel ID.
  - If provided, Telegram notifications can be sent for security events.

Note:
- If any channel credentials are missing or invalid, events are still logged in the platform, and failed notification attempts are tracked in the notification queue/audit flow.

## 7. Dataset Expectations

Default datasets are under AI_Smart_System/datasets.

Typical required columns:
- Environment data: timestamp, temperature, humidity, air_quality (or equivalent)
- Energy data: timestamp, energy_usage
- Maintenance data: timestamp, vibration, temperature, failure

The loaders support flexible timestamp parsing and clean invalid rows where possible.

## 8. Running Tests

From AI_Smart_System directory:

```powershell
cd "AI_Smart_System"
```

Run all non-E2E tests:

```powershell
..\.venv313\Scripts\python.exe -m pytest -q -m "not e2e"
```

Run browser E2E test (login + module switch + PDF download):

```powershell
$env:RUN_UI_E2E='1'
..\.venv313\Scripts\python.exe -m playwright install chromium
..\.venv313\Scripts\python.exe -m pytest -q -m e2e
```

Run full suite:

```powershell
$env:RUN_UI_E2E='1'
..\.venv313\Scripts\python.exe -m pytest -q
```

## 9. Performance Regression Gates

Performance test file:
- test_performance_regression.py

Default max runtime thresholds (seconds):
- PERF_MAX_MONITOR_SECONDS=2.0
- PERF_MAX_ENERGY_SECONDS=2.0
- PERF_MAX_MAINTENANCE_SECONDS=2.0

Override thresholds in shell before pytest:

```powershell
$env:PERF_MAX_MONITOR_SECONDS='1.8'
$env:PERF_MAX_ENERGY_SECONDS='1.5'
$env:PERF_MAX_MAINTENANCE_SECONDS='1.2'
..\.venv313\Scripts\python.exe -m pytest -q -m "not e2e"
```

## 10. CI Automation

CI workflow file:
- AI_Smart_System/.github/workflows/ci.yml

Pipeline behavior:
1. Runs non-E2E pytest on push/pull_request.
2. Runs browser E2E flow after unit/performance pass.
3. Fails build on regression.

## 11. Troubleshooting

### Streamlit does not start
- Ensure you are using .venv313 (Python 3.13), not .venv (3.15 alpha).
- Reinstall dependencies:

```powershell
pip install -r requirements.txt
```

### OpenCV face errors (cv2.face missing)
- Ensure opencv-contrib-python is installed (already in requirements).

### YOLO import/model errors
- Confirm ultralytics is installed.
- Confirm yolov8n.pt exists in AI_Smart_System.

### E2E test skipped
- Set RUN_UI_E2E=1 before running pytest.

## 12. Key Files to Understand First

- AI_Smart_System/app.py
- AI_Smart_System/environment_monitor.py
- AI_Smart_System/energy_prediction.py
- AI_Smart_System/predictive_maintenance.py
- AI_Smart_System/test_ui_e2e.py
- AI_Smart_System/test_performance_regression.py

## 13. Quick Start (Minimum Commands)

```powershell
cd "c:\Users\User\Downloads\AI-motion-Detection\AI-motion-Detection-d937c0f0649000d1cf29a3c8ca913594749dd022\aip physics project"
py -3.13 -m venv .venv313
.\.venv313\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv313\Scripts\python.exe -m streamlit run "AI_Smart_System\app.py" --server.port 8501
```

Then open http://localhost:8501 and sign in.
