"""Automatische Erkennung statischer Senderlogos.

Idee: Über ~15–20 Frames verteilt sind Logos Bereiche mit hohen Kanten (Gradient)
und sehr geringer zeitlicher Varianz. Schwarze Pillarbox-/Letterbox-Balken
(z. B. 4:3-Filme in 16:9) und ihre Kanten werden automatisch erkannt und
ausgeschlossen.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    score: float = 0.0

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


def _detect_active_rect(gray: np.ndarray, black_thr: float = 14.0) -> tuple[int, int, int, int]:
    """Erkennt den aktiven Bildbereich ohne schwarze Pillarbox-/Letterbox-Balken."""
    h, w = gray.shape[1:]
    # 90.-Perzentil über die Zeit: echte schwarze Balken bleiben dauerhaft dunkel
    p90 = np.percentile(gray, 90, axis=0)
    col_bright = np.percentile(p90, 90, axis=0) > black_thr
    row_bright = np.percentile(p90, 90, axis=1) > black_thr

    xs = np.flatnonzero(col_bright)
    ys = np.flatnonzero(row_bright)
    if len(xs) < w * 0.25 or len(ys) < h * 0.25:
        return 0, 0, w, h

    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    return x0, y0, x1, y1


def detect_logos(frames: list[np.ndarray], max_boxes: int = 2, edge_band: float = 0.3,
                 min_area_ratio: float = 0.0005, max_area_ratio: float = 0.05,
                 max_aspect: float = 5.5) -> list[Box]:
    if len(frames) < 3:
        return []
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames])
    h, w = gray.shape[1:]
    ax0, ay0, ax1, ay1 = _detect_active_rect(gray)
    aw, ah = max(1, ax1 - ax0), max(1, ay1 - ay0)

    grads = np.stack([cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) for g in gray])
    mean_grad = grads.mean(axis=0)
    min_grad = grads.min(axis=0)  # Kante muss in allen Frames vorhanden sein
    temporal_std = gray.std(axis=0)

    score = min_grad * (1.0 / (1.0 + temporal_std))

    # Schwarze Balken und einen Sicherheitsstreifen direkt an erkannten Balkenkanten ausblenden
    border_margin = 16
    valid = np.ones((h, w), np.float32)
    if ax0 > 8:
        valid[:, :min(w, ax0 + border_margin)] = 0.0
    if ax1 < w - 8:
        valid[:, max(0, ax1 - border_margin):] = 0.0
    if ay0 > 8:
        valid[:min(h, ay0 + border_margin), :] = 0.0
    if ay1 < h - 8:
        valid[max(0, ay1 - border_margin):, :] = 0.0
    score *= valid

    if float(score.max()) <= 0.0:
        return []
    score = cv2.normalize(score, None, 0, 1, cv2.NORM_MINMAX)

    # Mitte des aktiven Bildes abschwächen – Logos sitzen meist in Ecken/Rändern
    band = np.zeros((h, w), np.float32)
    by, bx = int(ah * edge_band), int(aw * edge_band)
    band[ay0:ay0 + by, ax0:ax1] = 1
    band[max(ay0, ay1 - by):ay1, ax0:ax1] = 1
    band[ay0:ay1, ax0:ax0 + bx] = 1
    band[ay0:ay1, max(ax0, ax1 - bx):ax1] = 1
    score *= (0.2 + 0.8 * band) * valid

    thr = max(0.15, float(np.percentile(score, 99.0)))
    mask = (score >= thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes: list[Box] = []
    active_area = float(aw * ah)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        # Sehr schmale Linien/Kantenstreifen (z. B. Balkenränder) ignorieren
        if bw < 14 or bh < 14:
            continue
        aspect = max(bw / float(bh), bh / float(bw))
        if aspect > max_aspect:
            continue
        ratio = (bw * bh) / active_area
        if not (min_area_ratio <= ratio <= max_area_ratio):
            continue
        s = float(mean_grad[y:y + bh, x:x + bw].mean() / (1.0 + temporal_std[y:y + bh, x:x + bw].mean()))
        pad = 4
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        boxes.append(Box(x0, y0, min(w - x0, bw + 2 * pad), min(h - y0, bh + 2 * pad), s))
    boxes.sort(key=lambda b: b.score, reverse=True)
    return boxes[:max_boxes]