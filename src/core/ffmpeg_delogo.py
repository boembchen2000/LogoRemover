"""Schnell-Modus: FFmpeg delogo mit Fortschritt."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from src.core.video_io import find_tool

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class DelogoBox:
    x: int
    y: int
    w: int
    h: int
    start: Optional[float] = None  # Sekunden
    end: Optional[float] = None


@dataclass
class Progress:
    fraction: float
    fps: float
    eta_seconds: float


def build_filter(boxes: Sequence[DelogoBox], width: int, height: int) -> str:
    parts = []
    for b in boxes:
        # delogo verlangt, dass die Box mind. 1 px vom Rand entfernt ist
        x, y = max(1, b.x), max(1, b.y)
        w, h = min(b.w, width - x - 1), min(b.h, height - y - 1)
        f = f"delogo=x={x}:y={y}:w={w}:h={h}"
        if b.start is not None and b.end is not None:
            f += f":enable='between(t,{b.start},{b.end})'"
        parts.append(f)
    return ",".join(parts) or "null"


def build_command(src: str | Path, dst: str | Path, boxes: Sequence[DelogoBox], width: int, height: int,
                  use_nvenc: bool = False, quality: int = 18) -> list[str]:
    ffmpeg_bin = find_tool("ffmpeg") or "ffmpeg"
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-vf", build_filter(boxes, width, height), "-map", "0:v:0", "-map", "0:a?", "-c:a", "copy"]
    if use_nvenc:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(quality)]
    else:
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(quality)]
    cmd += ["-progress", "pipe:1", "-nostats", str(dst)]
    return cmd


def run_delogo(src: str | Path, dst: str | Path, boxes: Sequence[DelogoBox], width: int, height: int,
               duration: float, use_nvenc: bool = False,
               on_progress: Optional[Callable[[Progress], None]] = None,
               should_cancel: Optional[Callable[[], bool]] = None) -> int:
    proc = subprocess.Popen(build_command(src, dst, boxes, width, height, use_nvenc),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            creationflags=_NO_WINDOW)
    fps, out_time = 0.0, 0.0
    speed = 0.0
    assert proc.stdout is not None
    for line in proc.stdout:
        if should_cancel and should_cancel():
            proc.terminate()
            break
        key, _, val = line.strip().partition("=")
        if key == "fps":
            fps = _f(val)
        elif key == "out_time_us":
            out_time = _f(val) / 1_000_000
        elif key == "speed":
            speed = _f(val.rstrip("x"))
        elif key == "progress" and on_progress and duration > 0:
            frac = min(1.0, out_time / duration)
            eta = (duration - out_time) / speed if speed > 0 else 0.0
            on_progress(Progress(frac, fps, eta))
    return proc.wait()


def _f(v: str) -> float:
    try:
        return float(v)
    except ValueError:
        return 0.0
