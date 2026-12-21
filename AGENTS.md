# AGENTS.md – Anweisungen für Codex

## Projektziel
Windows-Desktop-App (Python + PySide6), die TV-Senderlogos sauber aus Videodateien (MP4, MKV, TS, MOV, AVI) entfernt.

## Zielhardware
Windows 11, AMD Ryzen 9 9900X, 32 GB RAM, NVIDIA RTX 3070 Ti (8 GB VRAM).

## Zwei Entfernungs-Engines
1. **Schnell – FFmpeg `delogo` / OpenCV** (`src/core/ffmpeg_delogo.py`)
   - Mehrere Logo-Boxen, optional Zeitbereich `enable='between(t,start,end)'`.
   - Audio immer verlustfrei kopieren (`-c:a copy`), optional NVENC H.264 (`h264_nvenc`), sonst `libx264`.
   - Fortschritt über `-progress pipe:1` parsen (FPS, ETA).
2. **Sauber – KI-Inpainting per Crop auf der RTX 3070 Ti** (`src/core/ai_inpainter.py`)
   - Nur ein gepolsterter Ausschnitt um die Logomaske (ca. 256×256 – 384×384) wird inpainted.
   - Zeitliche Konsistenz über ProPainter (Video) bzw. LaMa (Einzelbild) als Plug-in-Backend; OpenCV Telea/NS als Fallback.
   - Weiche (gefederte) Kanten, Rückmontage in das unveränderte Original in voller Auflösung → 8 GB VRAM reichen, der Rest des Bildes bleibt 100 % scharf.

## Struktur
- `src/app.py` – Einstiegspunkt, Dark Theme
- `src/core/` – video_io, detector, ffmpeg_delogo, ai_inpainter
- `src/gui/main_window.py` – Hauptfenster
- `setup_env.ps1` – Umgebung (.venv, PyTorch CUDA, Abhängigkeiten, ffmpeg-Check)

## Feste Regeln des Nutzers
- Benutzeroberfläche komplett auf **Deutsch**.
- Jeder Download (z. B. Modelle) zeigt ein **sichtbares Fenster mit echten grafischen Fortschrittsbalken** (je Datei + gesamt) und Geschwindigkeit in **MB/s**.
- **Niemals laufende Audials-Aufnahmen oder Pinnacle Studio stören** (keine GPU-Last, keine schweren Jobs, nichts beenden), ohne vorher zu fragen.
- Modelle liegen in `models/` und werden nicht eingecheckt.

## Code-Stil
Python ≥ 3.10, Typannotationen, kleine Module, keine blockierenden Arbeiten im GUI-Thread (QThread/Worker nutzen).
