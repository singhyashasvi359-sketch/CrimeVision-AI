# CrimeVision AI

**Intelligent Multimodal Forensic Analysis Platform.** Combines images, video, audio and witness
statements into one timeline, answers questions about the evidence, and produces a PDF report.

> Educational decision-support prototype. Findings can be wrong and must be verified by a
> qualified person. It does not identify people or decide guilt.

## Features
| Area | What it does | Technology |
|---|---|---|
| Image analysis | People, vehicles, objects, weapon flags, annotated image | YOLOv8, OpenCV |
| Video analysis | Frame sampling, person tracking, motion, running / fall / contact cues | YOLOv8, OpenCV |
| Audio analysis | Speech-to-text with timestamps, sudden loud sounds | faster-whisper, FFmpeg |
| Statement NLP | Weapons, people, vehicles, actions, colours, clock times | Rule-based NLP |
| Fusion | One timeline, witness claims checked against visual detections | Python |
| Chat | Saved, cited answers; works offline, optional Gemini | Prompt engineering |
| Report | PDF with SHA-256 hashes, timeline and audit log | ReportLab |
| API and dashboard | REST API with a web UI | Flask, HTML/CSS/JS |

## Run it

**Windows:** install [Python 3.11](https://www.python.org/downloads/) (tick *Add to PATH*), then
double-click `start.bat`.

**macOS / Linux:** `./start.sh`

Open http://127.0.0.1:5000. The first setup downloads large AI libraries and models, so it needs
internet and can take a while. The three badges at the top right show which engines are installed.

For loud-sound detection also install [FFmpeg](https://ffmpeg.org/download.html)
(Windows: `winget install ffmpeg`).

**Lightweight mode** (no AI models): `pip install -r requirements.txt` then `python app.py`.

**Optional Gemini chat:** copy `.env.example` to `.env` and set `GEMINI_API_KEY`.
Case text is then sent to Google, so use only fictional data.

## Try it
1. Create a case.
2. Upload a photo with people or vehicles.
3. Upload `samples/witness_audio.wav` or `samples/witness_statement.txt` (both fictional).
4. Ask: *Was there a weapon?*, *How many people?*, *What happened?*
5. Download the PDF report.

## Tests
```
pip install -r requirements.txt pytest
python -m pytest -q
python scripts/smoke_ml.py     # real models; needs requirements-ml.txt
```

## Documentation
- [Project workflow (epics)](docs/PROJECT_WORKFLOW.md)
- [Architecture and API](docs/ARCHITECTURE.md)
- [Demo video script](docs/DEMO_SCRIPT.md)

## Limitations
- The default YOLOv8 model (COCO) has **no gun class**. It can flag knives, scissors and baseball
  bats. For firearms, supply weapon-trained weights through `CV_WEAPON_MODEL`.
- Running, fall and contact cues are simple geometric rules, not a trained action model.
- Statement NLP and the offline chat are keyword based and in English. They do not understand
  negation ("I did not see a knife" still lists *knife* as mentioned).
- Video analysis covers the first 5 minutes.
- The PDF report shows Latin (English) text only; other scripts will not render.
- Meant for local use. Set `CV_APP_PASSWORD` and use HTTPS before exposing it.

Third-party note: Ultralytics YOLO is licensed AGPL-3.0.
