# LogoRemover

Windows-Desktop-Anwendung (PySide6, Dark Mode) zum Entfernen statischer Senderlogos und Einblendungen aus Videos – mit zwei wählbaren Modi: **Schnell (FFmpeg Delogo)** und **Sauber (KI-Inpainting mit ProPainter)**.

## Rechtlicher Hinweis & Datenschutz

> **Nur für eigene Videos / rein private Nutzung.**
> LogoRemover ist ein technisches Videobearbeitungs-Werkzeug. Bitte nutze die Anwendung ausschließlich für eigene Aufnahmen bzw. Videos, an denen du die entsprechenden Rechte besitzt, und beachte das geltende Urheberrecht. Es werden keine Videos hochgeladen – die gesamte Verarbeitung läuft vollständig lokal auf deinem PC.

## Funktionen

- **Drag & Drop** oder Dateidialog (`.mp4`, `.mkv`, `.ts`, `.mov`, `.avi`)
- **Automatische Logo-Erkennung** für statische Einblendungen + manuelles Aufziehen mehrerer Rechteck-Masken
- **Sofort-Vorschau** (Vorher/Nachher am aktuellen Frame)
- **Zwei Export-Modi**:
  1. **Schnell: FFmpeg Delogo** – sehr schnell, ideal für dezente oder halbtransparente Eck-Logos
  2. **Sauber: KI-Inpainting (ProPainter)** – zeitlich konsistentes Video-Inpainting (optischer Fluss + Transformer) nur im gepolsterten Ausschnitt um das Logo, anschließend weiches Feather-Blending zurück ins unveränderte Originalbild
- **Verlustfreier Audio-Pass-Through** (`-c:a copy`), originale Auflösung und Framerate bleiben erhalten
- Optionales **NVENC-Hardware-Encoding** (H.264 über NVIDIA-GPU)
- Live-Fortschritt (FPS, Restzeit) und sauberer Abbruch während des Exports

## Voraussetzungen

- Windows 10/11 (64-Bit)
- Python 3.11 (64-Bit, über `py -3.11`)
- FFmpeg & FFprobe (z. B. `winget install Gyan.FFmpeg`)
- Empfohlen für den KI-Modus: NVIDIA-GPU mit CUDA (z. B. RTX 3070 Ti mit 8 GB VRAM)

## Installation

```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1
```

Das Skript:
1. erstellt die virtuelle Python-3.11-Umgebung (`.venv`),
2. installiert PyTorch mit CUDA 12.4 sowie alle benötigten Pakete,
3. klont [ProPainter](https://github.com/sczhou/ProPainter) nach `third_party/ProPainter`,
4. lädt die drei offiziellen ProPainter-Gewichte (`ProPainter.pth`, `recurrent_flow_completion.pth`, `raft-things.pth`) mit grafischem Fortschrittsfenster (MB/s) nach `weights/`.

## Starten

Doppelklick auf `start_logoremover.bat` oder in der Konsole:

```powershell
.\.venv\Scripts\python.exe -m src.app
```

## Tipps für RTX 3070 Ti (8 GB VRAM)

- **Crop-basiertes Inpainting:** ProPainter arbeitet standardmäßig nur auf dem gepolsterten Bereich um das Logo (auf ein Vielfaches von 16 px gerundet), nicht auf dem ganzen Full-HD-/4K-Bild. Das spart massiv VRAM und Zeit, während der Rest des Videos pixelgenau unangetastet bleibt.
- **VRAM-schonende Standardwerte:** `fp16=True`, `subvideo_length=50`, `neighbor_length=10`, `ref_stride=10` sowie automatisches `torch.cuda.empty_cache()` zwischen Blöcken – damit reichen 8 GB VRAM zuverlässig aus.
- **Parallel laufende Encoder vermeiden:** Während andere GPU-Encoder (z. B. Audials, UniConverter) laufen, sollte kein KI-Export oder NVENC gestartet werden.

## Projektstruktur

```text
LogoRemover/
├── src/
│   ├── app.py                  # Einstiegspunkt (Dark Mode)
│   ├── core/
│   │   ├── video_io.py         # ffprobe, FrameReader, FFmpeg-Writer
│   │   ├── detector.py         # Automatische Erkennung statischer Logos
│   │   ├── ffmpeg_delogo.py    # Schnell-Modus (FFmpeg delogo)
│   │   └── ai_inpainter.py     # Sauber-Modus (ProPainter Crop-Inpainting + Feather-Blending)
│   └── gui/
│       └── main_window.py      # Hauptfenster (PySide6)
├── setup_env.ps1               # Einrichtungs-Skript inkl. Modell-Downloader
├── start_logoremover.bat       # Starter ohne Konsolenfenster
├── requirements.txt
└── README.md
```
