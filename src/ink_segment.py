"""Segment sunspot candidates from a drawing.

Strategy:
  1. Restrict to the inside of the fitted disk.
  2. Adaptive-threshold the ink against the paper.
  3. Connected components -> filter by shape/size:
     - too small : noise / pen dots
     - too elongated : grid line / annotation stroke
     - touching disk boundary : likely circumference fragment
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from disk_fit import Disk, disk_mask


@dataclass
class SpotDet:
    cx: float
    cy: float
    area_pix: float
    bbox: tuple  # (x, y, w, h)
    eccentricity: float


def _component_eccentricity(stats_row, label_mask: np.ndarray) -> float:
    ys, xs = np.where(label_mask)
    if len(xs) < 5:
        return 0.0
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)
    if cov.shape != (2, 2):
        return 0.0
    eig = np.linalg.eigvalsh(cov)
    if eig[1] <= 0:
        return 0.0
    return float(np.sqrt(max(0.0, 1.0 - eig[0] / eig[1])))


def segment(image_bgr: np.ndarray, disk: Disk) -> List[SpotDet]:
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mask = disk_mask(image_bgr.shape, disk, shrink=0.96)
    # Adaptive threshold: dark ink becomes 255 on a 0 background
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, 35, 12,
    )
    thr = cv2.bitwise_and(thr, mask)
    # Light opening kills isolated paper-grain pixels
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(thr, 8)
    out: List[SpotDet] = []
    # Reasonable size band, expressed against disk area
    disk_area = np.pi * disk.r * disk.r
    min_a = max(8.0, disk_area * 1e-5)
    max_a = disk_area * 0.05
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < min_a or area > max_a:
            continue
        # Distance of component centroid from disk centre, normalised
        cx, cy = centroids[i]
        dnorm = np.hypot(cx - disk.cx, cy - disk.cy) / disk.r
        if dnorm > 0.95:
            continue
        ecc = _component_eccentricity(stats[i], labels == i)
        # Grid lines and stray strokes are very elongated
        if ecc > 0.97:
            continue
        out.append(SpotDet(
            cx=float(cx), cy=float(cy),
            area_pix=float(area),
            bbox=(int(x), int(y), int(ww), int(hh)),
            eccentricity=float(ecc),
        ))
    return out


def overlay(image_bgr: np.ndarray, spots: List[SpotDet]) -> np.ndarray:
    out = image_bgr.copy()
    for s in spots:
        x, y, ww, hh = s.bbox
        cv2.rectangle(out, (x, y), (x + ww, y + hh), (0, 0, 220), 2)
    return out
