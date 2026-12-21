"""Automatische Erkennung statischer Senderlogos.

Idee: Über ~15–20 Frames verteilt sind Logos Bereiche mit hohen Kanten (Gradient)
und sehr geringer zeitlicher Varianz. Bevorzugt werden Ecken/Ränder.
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


def detect_logos(frames: list[np.ndarray], max_boxes: int = 2, edge_band: float = 0.3,
                 min_area_ratio: float = 0.0005, max_area_ratio: float = 0.05) -> list[Box]:
    if len(frames) < 3:
        return []
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames])
    h, w = gray.shape[1:]
    grads = np.stack([cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) for g in gray])
    mean_grad = grads.mean(axis=0)
    min_grad = grads.min(axis=0)  # Kante muss in allen Frames vorhanden sein
    temporal_std = gray.std(axis=0)

    score = min_grad * (1.0 / (1.0 + temporal_std))
    score = cv2.normalize(score, None, 0, 1, cv2.NORM_MINMAX)
    # Mitte des Bildes abschwächen – Logos sitzen meist in Ecken/Rändern
    band = np.zeros((h, w), np.float32)
    by, bx = int(h * edge_band), int(w * edge_band)
    band[:by, :] = 1; band[-by:, :] = 1; band[:, :bx] = 1; band[:, -bx:] = 1
    score *= 0.2 + 0.8 * band

    thr = max(0.15, float(np.percentile(score, 99.0)))
    mask = (score >= thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes: list[Box] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        ratio = (bw * bh) / float(w * h)
        if not (min_area_ratio <= ratio <= max_area_ratio):
            continue
        s = float(mean_grad[y:y + bh, x:x + bw].mean() / (1.0 + temporal_std[y:y + bh, x:x + bw].mean()))
        pad = 4
        boxes.append(Box(max(0, x - pad), max(0, y - pad), min(w - x, bw + 2 * pad), min(h - y, bh + 2 * pad), s))
    boxes.sort(key=lambda b: b.score, reverse=True)
    return boxes[:max_boxes]
