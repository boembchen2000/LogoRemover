"""Sauber-Modus: KI-Inpainting nur im gepolsterten Ausschnitt um das Logo.

Ablauf je Frame:
1. ROI = Bounding-Box aller Masken + Padding, auf 256–384 px Kantenlänge gebracht.
2. Backend (ProPainter für Videos, LaMa für Einzelbilder, OpenCV als Fallback) füllt den Ausschnitt.
3. Gefederte Alpha-Maske blendet das Ergebnis nahtlos in das unveränderte Vollbild zurück.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import cv2
import numpy as np

Rect = tuple[int, int, int, int]  # x, y, w, h


@dataclass
class Roi:
    x: int
    y: int
    w: int
    h: int

    def slice(self, img: np.ndarray) -> np.ndarray:
        return img[self.y:self.y + self.h, self.x:self.x + self.w]


def build_mask(shape: tuple[int, int], rects: Sequence[Rect], dilate: int = 3) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for x, y, w, h in rects:
        mask[max(0, y):y + h, max(0, x):x + w] = 255
    if dilate:
        mask = cv2.dilate(mask, np.ones((dilate * 2 + 1,) * 2, np.uint8))
    return mask


def compute_roi(frame_shape: tuple[int, ...], rects: Sequence[Rect], pad: int = 48,
                min_size: int = 256, max_size: int = 384) -> Roi:
    fh, fw = frame_shape[:2]
    x0 = min(r[0] for r in rects); y0 = min(r[1] for r in rects)
    x1 = max(r[0] + r[2] for r in rects); y1 = max(r[1] + r[3] for r in rects)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    size_w = int(np.clip(x1 - x0 + 2 * pad, min_size, max(max_size, x1 - x0 + 2 * pad)))
    size_h = int(np.clip(y1 - y0 + 2 * pad, min_size, max(max_size, y1 - y0 + 2 * pad)))
    size_w, size_h = min(size_w, fw), min(size_h, fh)
    x = int(np.clip(cx - size_w / 2, 0, fw - size_w))
    y = int(np.clip(cy - size_h / 2, 0, fh - size_h))
    return Roi(x, y, size_w, size_h)


def feather_alpha(mask: np.ndarray, radius: int = 12) -> np.ndarray:
    """Weiche Alpha-Maske (0..1) für nahtloses Zurücksetzen."""
    grown = cv2.dilate(mask, np.ones((radius, radius), np.uint8))
    k = radius * 2 + 1
    alpha = cv2.GaussianBlur(grown.astype(np.float32) / 255.0, (k, k), 0)
    return np.clip(alpha, 0.0, 1.0)[..., None]


class InpaintBackend(Protocol):
    name: str

    def inpaint(self, crops: list[np.ndarray], masks: list[np.ndarray]) -> list[np.ndarray]:
        """Füllt maskierte Bereiche einer Crop-Sequenz (BGR uint8)."""
        ...


class OpenCVBackend:
    """Sofort nutzbarer Fallback ohne GPU (Telea oder Navier-Stokes)."""

    def __init__(self, method: str = "telea", radius: int = 5) -> None:
        self.name = f"OpenCV {method}"
        self.flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
        self.radius = radius

    def inpaint(self, crops: list[np.ndarray], masks: list[np.ndarray]) -> list[np.ndarray]:
        return [cv2.inpaint(c, m, self.radius, self.flag) for c, m in zip(crops, masks)]


class LamaBackend:
    """LaMa über simple-lama-inpainting (Einzelbild, GPU). Wird erst bei Bedarf geladen."""

    name = "LaMa"

    def __init__(self) -> None:
        from simple_lama_inpainting import SimpleLama  # type: ignore
        self._model = SimpleLama()

    def inpaint(self, crops: list[np.ndarray], masks: list[np.ndarray]) -> list[np.ndarray]:
        from PIL import Image
        out = []
        for c, m in zip(crops, masks):
            res = self._model(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)), Image.fromarray(m))
            arr = cv2.cvtColor(np.array(res), cv2.COLOR_RGB2BGR)
            out.append(cv2.resize(arr, (c.shape[1], c.shape[0])))
        return out


class ProPainterBackend:
    """Platzhalter für ProPainter (zeitlich konsistentes Video-Inpainting).

    TODO (Codex): ProPainter aus models/ProPainter laden und Crop-Sequenzen
    in Blöcken (z. B. 60–80 Frames, fp16) verarbeiten, damit 8 GB VRAM reichen.
    """

    name = "ProPainter"

    def inpaint(self, crops: list[np.ndarray], masks: list[np.ndarray]) -> list[np.ndarray]:
        raise NotImplementedError("ProPainter-Backend ist noch nicht eingebunden.")


def get_backend(preferred: str = "auto") -> InpaintBackend:
    if preferred in ("auto", "lama"):
        try:
            return LamaBackend()
        except Exception:
            pass
    return OpenCVBackend()


class CropInpainter:
    def __init__(self, rects: Sequence[Rect], frame_shape: tuple[int, ...],
                 backend: InpaintBackend | None = None) -> None:
        self.rects = list(rects)
        self.backend = backend or OpenCVBackend()
        self.roi = compute_roi(frame_shape, self.rects)
        full = build_mask(frame_shape[:2], self.rects)
        self.mask = self.roi.slice(full).copy()
        self.alpha = feather_alpha(self.mask)

    def process_batch(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        crops = [self.roi.slice(f).copy() for f in frames]
        filled = self.backend.inpaint(crops, [self.mask] * len(crops))
        out = []
        for f, crop, fill in zip(frames, crops, filled):
            res = f.copy()
            blended = crop.astype(np.float32) * (1 - self.alpha) + fill.astype(np.float32) * self.alpha
            r = self.roi
            res[r.y:r.y + r.h, r.x:r.x + r.w] = np.clip(blended, 0, 255).astype(np.uint8)
            out.append(res)
        return out

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        return self.process_batch([frame])[0]
