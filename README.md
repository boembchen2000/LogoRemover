# LogoRemover

Windows-Desktop-App zum sauberen Entfernen von TV-Senderlogos aus Videodateien (MP4, MKV, TS, MOV, AVI).

## Funktionen
- Video öffnen per Dialog oder Drag & Drop
- Logo-Bereiche per Maus aufziehen (mehrere Masken), oder **Logo automatisch erkennen**
- Zeitleiste zum Springen zu jedem Frame
- **Vorschau testen (aktueller Frame)** mit Vorher/Nachher-Vergleich
- Zwei Modi:
  - **Schnell: FFmpeg Delogo** – sehr schnell, Audio verlustfrei, optional NVENC
  - **Sauber: KI-Inpainting per Crop** – ProPainter/LaMa nur im Logo-Ausschnitt, nahtlos zurückgesetzt
- Export mit Fortschrittsbalken, FPS und Restzeit

## Architektur
```
src/
  app.py               Einstieg, Dark Theme
  core/video_io.py     ffprobe-Metadaten, Frames lesen/schreiben
  core/detector.py     automatische Erkennung statischer Logos
  core/ffmpeg_delogo.py  Schnell-Modus
  core/ai_inpainter.py   Sauber-Modus (Crop-Inpainting)
  gui/main_window.py   Hauptfenster
```

## Einrichtung
Voraussetzungen: Python 3.10+, FFmpeg im PATH, NVIDIA-Treiber.
```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```

## Start
Doppelklick auf `start_logoremover.bat`.

## Entwicklung mit Codex / VS Code
Ordner in VS Code öffnen, Codex liest `AGENTS.md` mit den Projektregeln. Änderungen in kleinen Schritten committen.
