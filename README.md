# Smart Face Recognition System with Intelligent Voice Interface

A complete production-quality, local-first Face Recognition System featuring an offline, interactive voice interface. Designed to run smoothly on standard laptops using a webcam and microphone with zero external cloud dependencies.

---

## Key Features

1. **Dual-Backend Face Recognition (Resilient)**
   * **Primary Backend**: `dlib` + `face_recognition` (deep learning 128-dimensional embedding model).
   * **Fallback Backend**: `MediaPipe` Face Detection + `ONNX Runtime` MobileFaceNet (automatically loaded if compiling `dlib` fails).
2. **Persistent Visitor Memory (AI Assistant)**
   * Unknown faces are never discarded. The system immediately registers them in a local SQLite database as persistent Visitors (e.g. `Visitor #1`).
   * On future detections, the system increments their `seen_count` and welcomes them back, reporting when they were last seen.
   * If they stay in the frame, a voice enrollment prompt is initialized to ask for their name, updating their profile seamlessly.
3. **Robust Voice Interaction (Offline)**
   * **Speech-to-Text (STT)**: Offline audio translation powered by Vosk.
   * **Text-to-Speech (TTS)**: Multi-threaded non-blocking speech announcements powered by `pyttsx3` (runs in a daemon thread so frame processing never freezes).
   * **Double-Check Confirmation**: State machine walks the user through "Can I know your name?" -> "Did you say Rahul?" -> "Yes" to confirm accuracy.
4. **Lightweight Anti-Spoofing (Liveness Check)**
   * Centroid coordinates micro-motion tracking. Rejects static photos held up to the camera and alerts `SUSPECTED SPOOF`.
5. **Modern Presentation Overlay**
   * Real-time OpenCV display overlay drawing bounding boxes, telemetry parameters, seen counts, liveness logs, and thread statuses.

---

## Folder Structure

```
face_recognition_system/
│
├── config/
│   └── config.yaml                 # Configuration parameters (backend, thresholds, timing, voice)
│
├── src/                            # Clean architecture packages
│   ├── infrastructure/             # Camera connection, SQLite WAL DB, Config loader
│   ├── domain/                     # Face engines, IoU Centroid Tracker, Liveness check, TTS thread, STT model
│   ├── application/                # Orchestrator pipeline loop, Voice FSM
│   ├── presentation/               # OpenCV overlays
│   └── models/                     # Person dataclasses
│
├── data/                           # Data storage (gitignored except keeps)
│   ├── database/                   # SQLite faces.db and ONNX models
│   ├── face_images/                # Enrolled crop JPEGs
│   ├── vosk_model/                 # Vosk speech acoustic folder
│   └── logs/                       # Rotating app log files
│
├── tests/                          # Automated Pytest suite
│   ├── conftest.py
│   └── unit/                       # Tracker, database, name extractor tests
│
├── scripts/                        # Utility operations
│   ├── setup_environment.py        # Automated download & configuration script
│   └── register_face_manual.py     # CLI pre-registration tool
│
├── requirements.txt                # Pinned dependencies
├── pyproject.toml                  # Pytest settings
└── main.py                         # Application entry point
```

---

## Quick Start (Automated Setup)

An automated setup utility is provided to install python packages, download the acoustic speech files (~40MB), download ONNX weights, and configure the directories.

### Windows (PowerShell)

1. Open a terminal inside the project directory.
2. Run the environment setup:
   ```powershell
   python scripts/setup_environment.py
   ```
   *Note: If `dlib` compilation fails because you don't have Visual Studio C++ compilers or CMake installed, the script will output a warning and tell you that the ONNX fallback is ready. You do NOT need to install anything else — the application will run automatically.*

3. Start the application:
   ```powershell
   python main.py
   ```

---

## Usage & Interface Controls

* **Webcam Window**:
  * Displays the live annotated feed.
  * Green Box: Registered/Named user.
  * Orange Box: Unregistered Visitor (Visitor Memory active).
  * Red Box: Spoof warning or error state.
* **Keyboard Commands**:
  * Press **`q`** inside the webcam window to exit the application.
  * Press **`k`** inside the webcam window to override voice enrollment and type a name manually in the terminal console.
* **Telemetry Dashboard (Top-Left)**:
  * Shows FPS, active detection engine backend, and voice enrollment state telemetry.

---

## Manual CLI Pre-Registration

If you want to pre-register yourself or other users before running the live loop:
```bash
python scripts/register_face_manual.py --name "Rahul" --image "path/to/my_photo.jpg"
```
This will detect the face, extract its embedding, save a JPEG crop, and insert the profile as a named user directly into the database.

---

## Running Tests

To run the automated validation tests:
```bash
pytest
```
This runs the unit tests and outputs code coverage analytics.
