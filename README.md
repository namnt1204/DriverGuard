# DriverGuard — on-device DMS demo

An end-to-end, privacy-first driver monitoring demo. It has deterministic simulation scenarios for reliable presentations and an optional MediaPipe webcam path for EAR, MAR and landmark-based head pose.

> 📖 **Developer Guide:** Hướng dẫn cài đặt chi tiết & Luồng kiến trúc dành cho Developer xem tại: [README_DEV.md](README_DEV.md).

## Five-minute demo

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cv.txt
python -m uvicorn backend.app.main:app --reload
```

Open <http://127.0.0.1:8000>. Start with **Simulation → Normal**, then select **Drowsy** and wait about 1.5 seconds for HIGH. Compare **Phone Parked** with **Phone Highway** to show the speed context multiplier. Use the feedback buttons in Event history. Switch to **Live CV** to use the webcam. The backend owns the camera exclusively and provides a mirrored, annotated localhost preview; the risk pipeline and telemetry receive metadata only.

If MediaPipe is not needed, install `requirements-dev.txt` instead. LIVE CV then fails safely to `UNKNOWN`; simulation remains fully functional. This repository also serves a no-build dashboard from FastAPI, so Node is not required for the presentation.

## Architecture

```text
Camera / video / scenario
  → Quality Agent (raw frame)
  → Vision Agent  (raw frame → metadata)
  → Temporal Agent
  → Risk Agent ← CAN Simulator
  → Memory Agent
  → Alert Agent
  → metadata-only SQLite + FastAPI WebSocket
  → React dashboard / no-build fallback
```

Only Quality and Vision receive raw frames. No frame, crop, image, embedding or base64 value exists in downstream schemas, telemetry, or the database. LIVE CV exposes one annotated JPEG at a time through a localhost-only MJPEG preview; it is replaced in RAM and never written to disk. Low quality and sunglasses produce `UNKNOWN`, never an inferred `CLOSED`. DriverGuard only warns—it never brakes, steers or controls a vehicle.

## Scenarios

| Scenario | Expected result |
|---|---|
| NORMAL | Open eyes, 50 km/h, LOW |
| BLINK | Short closures counted as blinks, no drowsiness alert |
| DROWSY | Prolonged closure, rising PERCLOS, HIGH |
| YAWNING | Repeated valid yawns, rising fatigue trend |
| LOOK_AWAY | Persistent yaw beyond 25° |
| PHONE_HIGHWAY | Persistent phone at 80 km/h, HIGH |
| PHONE_PARKED | Phone at 0 km/h, LOW/MEDIUM |
| SUNGLASSES | Eye state UNKNOWN, not CLOSED |

## 5-minute demo script

Before presenting, run the backend and open <http://127.0.0.1:8000>. The production React build is served directly by FastAPI. If developing with Vite, use <http://localhost:5173> instead.

### 0:00–0:30 — Establish the privacy boundary

1. Click **RESET TRIP**.
2. Point to the badges: **ON-DEVICE VISION**, **TELEMETRY: METADATA ONLY**, **LOCAL PREVIEW**, and **NO IMAGE STORED**.
3. Explain: only Quality and Vision may inspect a local frame. Temporal, Risk, storage and WebSocket receive metadata only; the separate annotated preview stays local and is never persisted.

### 0:30–1:05 — Normal baseline

1. Keep **SIMULATION** selected.
2. Select **NORMAL**.
3. Point to open eyes, approximately 50 km/h, low PERCLOS and `LOW` risk.
4. Explain: speed is only a context multiplier. It cannot create risk without behavioral evidence.

### 1:05–1:35 — A blink is not drowsiness

1. Select **BLINK**.
2. Watch Eye state briefly change to `CLOSED` and return to `OPEN`.
3. Point out that risk stays `LOW`.
4. Explain: the 200 ms closure is counted as a blink; TemporalAgent does not treat one frame or a normal blink as prolonged closure.

### 1:35–2:20 — Drowsiness and alert acknowledgement

1. Select **DROWSY**.
2. Wait approximately 2–3 seconds.
3. Point to increasing eye-closure duration/PERCLOS, fatigue trend, risk score and the `HIGH` alert.
4. Click **ACKNOWLEDGE ALERT**.
5. Explain: scenario code emits only realistic vision metadata. TemporalAgent calculates duration and PERCLOS; RiskAgent calculates the score with hysteresis.

### 2:20–3:20 — Same behavior, different driving context

1. Select **PHONE_PARKED** and wait about 2 seconds.
2. Point to phone detection at 0 km/h and the lower risk.
3. Select **PHONE_HIGHWAY** and wait about 2 seconds.
4. Point to the same persistent phone behavior at 80 km/h and the higher risk/alert.
5. Explain: speed changes severity as context but never generates risk by itself.

### 3:20–4:00 — Low confidence must fail safely

1. Select **SUNGLASSES**.
2. Point to Eye state `UNKNOWN`, not `CLOSED`.
3. Explain: UNKNOWN intervals are excluded from the PERCLOS denominator and low confidence attenuates risk rather than increasing it.

### 4:00–4:35 — Human-in-the-loop feedback

1. In **Event history**, choose an event produced by DROWSY or PHONE_HIGHWAY.
2. Click **Correct**, **False Positive**, or **Unsure**.
3. Explain: only event metadata and reviewer feedback are stored in SQLite; there is no image/blob column.

### 4:35–5:00 — Close the demo

1. Optionally select **YAWNING** to show fatigue trend, or **LOOK_AWAY** to show its persistent-duration counter.
2. Click **RESET TRIP** to return to a clean `NORMAL` baseline and clear demo event metadata.
3. Close with: DriverGuard is deterministic, explainable, privacy-first, and never controls brakes or steering.

## Development

Run all tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run the Vite/React source when Node 20+ is available:

```powershell
cd frontend
npm ci
npm run dev
```

Useful endpoints:

- `GET /api/health`
- `WS /ws/telemetry`
- `GET|POST /api/control`
- `GET|PUT /api/settings`
- `GET /api/events`
- `POST /api/events/{id}/feedback`
- `POST /api/alerts/{id}/acknowledge`
- `GET /metrics`

Thresholds are engineering defaults in `edge/config/*.yaml` and require calibration before any real-world evaluation. Runtime settings are intentionally session-only.

## Repository map
## Project Structure

A modular, multi-agent architecture separating perception, temporal tracking, risk assessment, and telemetry broadcasting:

```text
edge/
  orchestrator.py, event_bus.py
  agents/       quality, vision, temporal, risk, memory, alert, telemetry
  schemas/      metadata-only Pydantic contracts
  config/       calibrated-at-runtime YAML defaults
backend/app/    FastAPI, WebSocket and SQLite repository
frontend/       React + Vite + TypeScript source
frontend-fallback/ no-Node dashboard served by FastAPI
simulator/      fake CAN source
samples/        local-video guidance
tests/          temporal, risk, scenario, API and privacy tests
DriverGuard/
├── backend/                  # FastAPI web server and database
│   └── app/
│       ├── main.py           # Application entrypoint, REST endpoints & WebSocket handler
│       └── db/
│           └── database.py   # SQLite database (metadata & event logs only, zero images)
├── edge/                     # Core on-device DMS pipeline & agents
│   ├── orchestrator.py       # Pipeline orchestrator managing agent lifecycles & data flow
│   ├── event_bus.py          # Asynchronous publish/subscribe message bus
│   ├── config_loader.py      # Dynamic configuration loader for YAML thresholds
│   ├── agents/               # Autonomous edge processing agents
│   │   ├── quality_agent.py  # Image quality & lighting assessment (raw frame inspection)
│   │   ├── vision_agent.py   # MediaPipe facial landmarks, EAR, MAR & head pose calculation
│   │   ├── phone_detector.py # YOLOv4-tiny cell phone detector with debounce filtering
│   │   ├── temporal_agent.py # Temporal windowing, PERCLOS, blink counting & look-away duration
│   │   ├── risk_agent.py     # Multi-factor risk engine (fatigue + distraction + speed context)
│   │   ├── memory_agent.py   # Short-term session memory & driver baseline tracker
│   │   ├── alert_agent.py    # Alert generation, rate-limiting, deduplication & acknowledgement
│   │   └── telemetry_agent.py# Telemetry payload aggregation for backend distribution
│   ├── schemas/              # Pydantic data schemas enforcing metadata-only contracts
│   │   ├── vision.py         # Face landmarks, eye/mouth states, head pose models
│   │   ├── temporal.py       # Rolling metrics, PERCLOS, closure duration models
│   │   ├── risk.py           # Risk scores, factor breakdowns, driver status models
│   │   └── alert.py          # Alert levels, acknowledge states, event payloads
│   ├── config/               # Calibrated thresholds and tuning parameters (YAML)
│   │   ├── thresholds.yaml   # EAR, MAR, head angle thresholds & time limits
│   │   ├── risk.yaml         # Risk weighting factors & speed context multipliers
│   │   └── alerts.yaml       # Alert severity levels, cooldowns & trigger criteria
│   └── models/               # Pre-trained edge model configs (YOLOv4-tiny cfg)
├── frontend/                 # Primary dashboard (React + TypeScript + Vite)
│   └── src/                  # Reactive UI components for real-time telemetry visualization
├── frontend-fallback/        # Standalone, no-build fallback dashboard (Vanilla HTML/CSS/JS)
├── simulator/                # Simulation harness
│   └── can_simulator.py      # Vehicle CAN bus telematics simulator (speed, steering, gears)
├── samples/                  # Video sample guides for offline webcam emulation
└── tests/                    # Automated test suite (Pytest)
    ├── test_vision.py        # Facial landmark & head pose validation
    ├── test_temporal.py      # PERCLOS, blink detection & duration window tests
    ├── test_risk.py          # Risk calculation & speed multiplier tests
    ├── test_scenarios.py     # End-to-end deterministic scenario verifications
    ├── test_privacy.py       # Privacy firewall tests (ensures 0 raw image leakage)
    └── test_phone_detector.py# Phone detection debounce & failure handling tests
```

### Key Components & Responsibilities

- **`edge/` (On-Device Edge Pipeline)**:
  - **`orchestrator.py`**: Manages the processing loop, handles frame acquisition (webcam/video) or scenario simulation, and coordinates data flow through agents.
  - **`agents/`**: Autonomous micro-agents with clear division of responsibilities:
    - **`QualityAgent`** & **`VisionAgent`**: The *only* components permitted to inspect raw camera frames. They extract numeric metrics (EAR, MAR, Euler angles) and immediately discard the frame.
    - **`PhoneDetector`**: Runs YOLOv4-tiny for cell phone detection at reduced framerates with debounce logic to prevent spurious spikes.
    - **`TemporalAgent`**: Calculates rolling-window temporal metrics such as PERCLOS (percentage of eye closure), blink duration vs. prolonged closure, and persistent look-away time.
    - **`RiskAgent`**: Multi-factor scoring engine combining fatigue, distraction, and vehicle speed context with hysteresis to prevent alert flickering.
    - **`MemoryAgent` & `AlertAgent`**: Track driver baseline history, emit alert tiers (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), and handle driver acknowledgement states.
    - **`TelemetryAgent`**: Packages sanitized numeric telemetry for backend distribution.
  - **`schemas/`**: Pydantic models acting as a privacy firewall. Enforces that downstream consumers receive strictly numerical metadata—no image bytes, base64 strings, or facial embeddings.
  - **`config/`**: YAML files defining operational thresholds (e.g. eye closure duration for drowsiness, yaw angle for look-away, risk weights).

- **`backend/` (FastAPI & Persistence)**:
  - Exposes REST endpoints for system control, threshold settings, and alert acknowledgement.
  - Hosts `/ws/telemetry` WebSocket for low-latency streaming of numeric metrics to dashboards.
  - Manages SQLite persistence for trip summaries, risk events, and human-in-the-loop validation labels (no image or binary blob storage).

- **`frontend/` & `frontend-fallback/` (Monitoring Dashboard)**:
  - **`frontend/`**: Full-featured React + TypeScript + Vite SPA featuring live telemetry gauges (EAR, MAR, PERCLOS, Head Pose 3D orientation), risk score trajectory, active alert banners, and scenario control.
  - **`frontend-fallback/`**: Zero-dependency, vanilla HTML/CSS/JavaScript dashboard served directly by FastAPI if Node.js/npm is not installed.

- **`simulator/` (Vehicle CAN Bus Simulator)**:
  - Simulates vehicle telemetry (speed, steering angle, turn signals, gear) to feed real-time driving context (e.g., distinguishing phone use while parked at 0 km/h vs. driving at 80 km/h on a highway).

- **`tests/` (Verification & Privacy Guarantee)**:
  - Comprehensive Pytest test suite covering temporal state transitions, risk hysteresis, simulation scenario fidelity, and privacy boundary enforcement (asserting zero frame leakage into schemas and telemetry).

LIVE CV phone detection uses OpenCV DNN with the packaged YOLOv4-tiny COCO model (`cell phone`, class 67). It runs at a lower rate than face landmarks and applies enter/exit debounce before emitting metadata, so a single false detection cannot immediately create an alert. If model loading or inference fails, the face pipeline continues and reports the detector as unavailable.

## Runtime configuration

All variables are optional and have demo-safe defaults:

| Variable | Default | Purpose |
|---|---:|---|
| `DRIVERGUARD_DB` | `driverguard.db` | SQLite metadata database path |
| `DRIVERGUARD_SOURCE` | `simulation` | Startup source: `simulation` or `live_cv` |
| `DRIVERGUARD_CAMERA` | `0` | OpenCV camera index |
| `DRIVERGUARD_CAMERA_BACKEND` | `auto` | Windows capture backend: `auto`, `dshow`, or `msmf` |
| `DRIVERGUARD_MEDIAPIPE_CACHE` | system temp | ASCII-only MediaPipe asset cache; useful when the project path contains Unicode |

On PowerShell, set them before starting Uvicorn when needed:

```powershell
$env:DRIVERGUARD_SOURCE = "simulation"
$env:DRIVERGUARD_CAMERA = "0"
$env:DRIVERGUARD_CAMERA_BACKEND = "dshow"
$env:DRIVERGUARD_DB = "driverguard.db"
```

For development tests, install both the test tools and optional LIVE CV backend:

```powershell
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-cv.txt
```

## Docker (simulation demo)

Docker is provided only after local verification:

```powershell
docker compose up --build
```

Then open <http://127.0.0.1:8000>. Webcam device forwarding is platform-specific; use the verified local command for LIVE CV.
