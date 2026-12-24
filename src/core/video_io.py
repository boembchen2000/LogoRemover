"""Video-Metadaten (ffprobe), Frame-Zugriff (OpenCV) und Writer-Hilfen."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".ts", ".mov", ".avi")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    codec: str = ""
    has_audio: bool = False


def find_tool(name: str) -> Optional[str]:
    """Findet ein CLI-Werkzeug (z. B. ffmpeg/ffprobe) im PATH oder im WinGet-Links-Ordner."""
    found = shutil.which(name)
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        winget_link = Path(local_app) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
        if winget_link.is_file():
            return str(winget_link)
        pkg_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkg_root.is_dir():
            for match in pkg_root.glob(f"Gyan.FFmpeg*/*/bin/{name}.exe"):
                if match.is_file():
                    return str(match)
    return None


def tool_available(name: str) -> bool:
    return find_tool(name) is not None


def probe(path: str | Path) -> VideoInfo:
    """Liest Metadaten über ffprobe, Fallback auf OpenCV."""
    path = Path(path)
    ffprobe_bin = find_tool("ffprobe")
    if ffprobe_bin:
        out = subprocess.run(
            [ffprobe_bin, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
            capture_output=True, text=True, creationflags=_NO_WINDOW,
        )
        if out.returncode == 0:
            data = json.loads(out.stdout)
            streams = data.get("streams", [])
            v = next((s for s in streams if s.get("codec_type") == "video"), None)
            if v:
                num, _, den = v.get("avg_frame_rate", "25/1").partition("/")
                fps = float(num) / float(den or 1) if float(den or 1) else 25.0
                duration = float(data.get("format", {}).get("duration", 0) or 0)
                frames = int(v.get("nb_frames", 0) or round(duration * fps))
                return VideoInfo(path, int(v["width"]), int(v["height"]), fps, frames, duration,
                                 v.get("codec_name", ""), any(s.get("codec_type") == "audio" for s in streams))
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return VideoInfo(path, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         fps, n, n / fps if fps else 0.0)
    finally:
        cap.release()


class FrameReader:
    """Wahlfreier Zugriff auf Frames (BGR)."""

    def __init__(self, path: str | Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise IOError(f"Video kann nicht geöffnet werden: {path}")
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self, index: int) -> Optional[np.ndarray]:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, index))
        ok, frame = self.cap.read()
        return frame if ok else None

    def iter_frames(self) -> Iterator[np.ndarray]:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield frame

    def sample(self, count: int = 18) -> list[np.ndarray]:
        n = max(self.frame_count, 1)
        idx = np.linspace(n * 0.05, n * 0.95, count).astype(int)
        return [f for f in (self.read(int(i)) for i in idx) if f is not None]

    def close(self) -> None:
        self.cap.release()


def open_ffmpeg_writer(out_path: str | Path, width: int, height: int, fps: float,
                       audio_source: Optional[str | Path] = None, use_nvenc: bool = False,
                       crf: int = 18) -> subprocess.Popen:
    """Startet einen FFmpeg-Prozess, der rohe BGR-Frames über stdin annimmt und Audio verlustfrei kopiert."""
    ffmpeg_bin = find_tool("ffmpeg") or "ffmpeg"
    cmd = [ffmpeg_bin, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "pipe:0"]
    if audio_source:
        cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"]
    if use_nvenc:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(crf)]
    else:
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf)]
    cmd += ["-pix_fmt", "yuv420p", str(out_path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
