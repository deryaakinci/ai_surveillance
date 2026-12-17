# AI Surveillance System

A graduation-project prototype that analyses video files and their audio track with deep-learning models, fuses the two results with rules, and sends alerts to a Flutter app over WebSockets. It runs on recorded files, not on live cameras or microphones, and is not production-ready (see [Known Limitations](#known-limitations)).

---

## Team

| Name | Student No | Role |
|------|-----------|------|
| Derya Akıncı | 22450272 | Project Manager / AI Developer |
| Ege İşcan | 22000344 | Backend Developer |
| Alper Hatipoğlu | 21000058 | Frontend Developer |

**Supervisor:** Prof. Dr. Ekrem Varoğlu  
**Course:** CMPE 406 – Graduation Project  
**University:** Eastern Mediterranean University  
**Semester:** Spring 2025–2026
---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Features](#features)
3. [Tech Stack](#tech-stack)
4. [Setup Guide](#setup-guide)
5. [User Guide](#user-guide)
6. [Troubleshooting](#troubleshooting)
7. [Known Limitations](#known-limitations)

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                   Recorded video file input                  │
│            (frames + audio track via ffmpeg)             │
└────────────────────┬─────────────────────────────────────────┘
                     │
          ┌──────────▼───────────┐
          │    AI Models Layer   │
          │  ┌────────────────┐  │
          │  │AudioAnomalyDe- │  │  ← 7 classes (6 threats + normal)
          │  │   tector       │  │    3-block Conv2D, Mel-spectrograms
          │  │  (AudioCNN)    │  │    silence guard · top-2 check  
          │  └───────┬────────┘  │
          │  ┌───────▼────────┐  │
          │  │VisualAnomaly   │  │  ← EfficientNet-V2-S classifier
          │  │  Detector      │  │    + dedicated Weapon YOLO
          │  │(EfficientNet + │  │    + YOLOv8n knife fallback 
          │  │  Weapon YOLO)  │  │    5-view TTA · weapon streak   
          │  └───────┬────────┘  │
          │  ┌───────▼────────┐  │
          │  │ FusionEngine   │  │  ← Confidence floors
          │  └───────┬────────┘  │     cross-modal upgrade / override
          └──────────┼───────────┘     weapon upgrade · severity scoring
                     │            
          ┌──────────▼───────────┐
          │   FastAPI Backend    │  ← REST + WebSocket
          │   PostgreSQL / ORM   │    Signed auth tokens
          │   Static snapshots   │
          └──────────┬───────────┘
                     │ WebSocket / REST
          ┌──────────▼───────────┐
          │    Flutter Mobile    │  ← Android / iOS
          │    App               │            
          └──────────────────────┘
```

---

## Features

### AI Models

| Layer | Class | Backbone | Details |
|---|---|---|---|
| Audio | `AudioAnomalyDetector` | `AudioCNN` | 3-block Conv2D on 128-band Mel-spectrograms; silence guard skips inference when peak amplitude < 0.002; top-2 softmax borderline check |
| Visual | `VisualAnomalyDetector` | EfficientNet-V2-S + YOLOv8 | EfficientNet-V2-S multi-label classifier with 5-view TTA; optional dedicated weapon YOLO (weights and training script not in this repository); base YOLOv8n knife-only fallback; 2-frame streak guard on YOLO weapon hits |
| Fusion | `FusionEngine` | — | Confidence floors, cross-modal upgrade/override, weapon upgrade, agreement/penalty scoring, severity assignment |

**Audio classes (7):** `normal` · `gunshot` · `impact` · `distress_sounds` · `forced_entry` · `fight_sounds` · `siren`

**Visual classes (7):** `normal` · `weapon_detected` · `explosion` · `car_crash` · `violence` · `person_down` · `intrusion_detected`

**Visual inference details:**
- Default confidence threshold: **0.55**; per-class override: `violence` → **0.35** (improves recall when weapon activation suppresses it)
- Priority order (most critical first): `weapon_detected` › `explosion` › `person_down` › `violence` › `intrusion_detected` › `car_crash`
- If the highest-confidence anomaly outscores the primary by > 0.15, the primary is re-ranked by confidence
- `weapon_detected` is excluded from the EfficientNet head — YOLO is the sole weapon authority

**Severity levels:**

| Level | Triggers |
|---|---|
| 🔴 High | `weapon_detected` · `person_down` · `explosion` · `intrusion_detected` · `violence` · `gunshot` · `distress_sounds` · `fight_sounds` · `forced_entry` · `impact` |
| 🟡 Medium | `car_crash` |
| 🟢 Low | everything else |

### Fusion Logic

The `FusionEngine.fuse()` method runs the following pipeline in order. The thresholds and multipliers are hand-set rules, not learned or calibrated.

1. **Confidence floors** — audio below **0.35** and visual below **0.30** are demoted to `normal`.
2. **Audio suppression** — if visual is confidently normal (≥ 0.90), an audio-only anomaly is suppressed.
3. **Cross-modal upgrade** — if visual is uncertain (0.40–0.80 "normal" confidence) but audio is anomalous, the visual label is upgraded to a compatible threat class using a fixed mapping (`gunshot` → `weapon_detected`, `fight_sounds`/`distress_sounds` → `violence`, `forced_entry` → `intrusion_detected`, `impact` → `car_crash`, `siren` → `intrusion_detected`) and floored at 0.60.
4. **Cross-modal consistency override** — when both modalities are anomalous but semantically incompatible (based on `AUDIO_VISUAL_COMPAT` map), the audio label is replaced with the visual label and the audio confidence is multiplied by 0.3. The floor check is re-applied after this penalty.
5. **Weak visual suppression** — a visual-only anomaly below **0.70** (non-critical) or **0.60** (critical) is suppressed when audio is confidently silent.
6. **Weapon upgrade** — `gunshot` audio + `violence` / `intrusion_detected` / `person_down` visual → promoted to `weapon_detected` (visual confidence floored at 0.65).
7. **Fused score**:
   - Both modalities agree → `max(a_conf, v_conf) × 1.15` (15 % boost, capped at 1.0)
   - Both anomalous but different → `max(a_conf, v_conf) × 0.85` (15 % penalty)
   - One modality fires → raw `max(a_conf, v_conf)`
8. **Alert flag** — set if either label is non-normal or any secondary visual detection ≥ 0.50 is a critical class.

**`AUDIO_VISUAL_COMPAT` map** (audio label → acceptable visual labels):

| Audio | Compatible Visual Labels |
|---|---|
| `gunshot` | `weapon_detected`, `violence`, `person_down` |
| `impact` | `explosion`, `person_down`, `car_crash` |
| `distress_sounds` | `violence`, `person_down`, `intrusion_detected` |
| `forced_entry` | `intrusion_detected` |
| `fight_sounds` | `violence`, `person_down`, `weapon_detected`, `intrusion_detected` |
| `siren` | `car_crash`, `person_down`, `explosion` |

### Alert De-duplication

- `AlertLogic` suppresses a repeat of the same label pair within 30 seconds **only for non-critical labels**. Critical threats are never suppressed by it.
- The demo backend creates one alert per user for each audio/visual label pair per demo run.

### Backend

- **FastAPI** with a WebSocket connection manager (per-user channels).
- **SQLAlchemy + PostgreSQL** — `Event`, `Alert`, and `User` tables.
- **Authentication** — bcrypt password hashes and HMAC-SHA256 signed tokens with expiry (custom format, not standard JWT).
- **Demo broadcast endpoint** — stores each analysed chunk for every registered user and pushes alerts.
- **Snapshot serving** — static endpoint for JPEG frame snapshots linked to alerts.

### Mobile App (Flutter)

| Screen | Description |
|---|---|
| Login / Sign-up | Email and password; token kept in device secure storage |
| Dashboard | Status and recent alerts |
| Alerts | Alert list with severity badges |
| Alert Detail | Event detail and snapshot image |
| Analytics | Charts (`fl_chart`) over historical data |
| History | Past events |
| Account | Profile and password |

The app receives alerts over a WebSocket and also polls the REST API.

---

## Tech Stack

| Layer | Technology | Version |
|---|---|---|
| AI / ML | PyTorch | 2.10.0 |
| AI / ML | torchaudio | 2.10.0 |
| AI / ML | torchvision | 0.25.0 |
| AI / ML | Librosa | 0.11.0 |
| AI / ML | OpenCV | 4.13.0 |
| AI / ML | Ultralytics YOLOv8 | 8.4.23 |
| Backend | FastAPI | 0.135.1 |
| Backend | SQLAlchemy | 2.0.48 |
| Backend | PostgreSQL (psycopg2-binary) | 2.9.11 |
| Backend | Uvicorn | 0.42.0 |
| Mobile | Flutter / Dart | SDK 3.x |
| Mobile | Provider, fl_chart, web_socket_channel | — |
| Hardware acceleration | Apple MPS (M-series) / CUDA | — |

---

## Setup Guide

### Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.11+ |
| PostgreSQL | 14+ |
| Flutter SDK | 3.x |
| Apple Silicon Mac | Optional (MPS acceleration) |

---

### Step 1 — Clone the Repository

```bash
git clone https://github.com/deryaakinci/ai_surveillance.git
cd ai_surveillance
```

Run all commands below from the repository root (model paths are relative).

---

### Step 2 — Python Environment

```bash
python -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

Video analysis also needs `ffmpeg` on your PATH for the audio track.

---

### Step 3 — Environment Variables

Create a `.env` file:

```env
DATABASE_URL=postgresql://user:password@localhost:5432/surveillance
SECRET_KEY=replace_with_a_long_random_string
```

Always set `SECRET_KEY`. Without it the backend silently uses a default value that is visible in the source code.

---

### Step 4 — Database

Tables are created on the first backend start. Optional dummy data:

```bash
python seed_db.py
```

---

### Step 5 — Provide Model Weights and Data

**Trained weights and datasets are not included in this repository.** Put your data under `simulation/datasets/` (`audio/<label>/`, `video/<label>/`, `image/<label>/`), then train:

```bash
python ai_models/audio/train_audio_model.py          # AudioCNN
python ai_models/visual/train_visual_classifier.py   # EfficientNet-V2-S (used for inference)
```

The optional weapon detector is loaded from `ai_models/visual/saved_model/weapon_detector/weights/best.pt`.

---

### Step 6 — Start the Backend

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

API docs: [http://localhost:8000/docs](http://localhost:8000/docs). Do not expose this server to an untrusted network.

---

### Step 7 — Run the Mobile App

```bash
cd mobile_app
flutter pub get
flutter run
```

The backend address defaults to `127.0.0.1:8000`. For a physical device or Android emulator, change it in **both** `lib/services/api_service.dart` and `lib/services/websocket_service.dart`.

---

## User Guide

1. Start the backend and the app, then sign up.
2. In another terminal, analyse a video that has an audio track:
   ```bash
   python simulation/demo_video_runner.py --video path/to/video.mp4
   ```
3. Alerts appear in the app as each 3-second chunk is processed.

If the audio cannot be extracted, the runner sends a warning and continues with video only. If there is no video stream, it stops.

### Sample check

```bash
python evaluate_models.py
```

Prints the prediction for one sample per class. This is a smoke test, not an accuracy evaluation.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `psycopg2` connection refused | Make sure PostgreSQL is running |
| `ModuleNotFoundError` | Activate the virtual environment and run from the repository root |
| "Visual model not loaded" | Train the classifier (Step 5) |
| No audio analysis | Install `ffmpeg` |
| App won't connect | Update the address in both service files (Step 7) |

---

## Known Limitations

- **Not tested on live sensors.** Input is recorded files.
- **No reproducible benchmark.** Datasets, weights and evaluation results are not part of the repository.
- **Security.** The WebSocket endpoint and demo broadcast endpoints require no authentication, CORS allows any origin, and `SECRET_KEY` has an insecure fallback.
- **Unused code.** Abandoned-object tracking (`FusionEngine.process_frame`), sensor health monitoring (`SystemHealthMonitor`) and the fine-tuned surveillance YOLO path are not connected to the running pipeline.
- **Scenario runner.** `simulation/runner.py` imports `simulation.scenarios.base`, but the file is at `simulation/base.py`, so it does not run as is.
- **Analytics "accuracy"** is the average model confidence, not measured accuracy.