"""Fit the solar disk on a drawing.

Hough-circle is brittle if the radius range is wrong, so the radius search is
constrained to 30%-50% of the image's shorter side — a band that comfortably
covers Specola-style page layouts.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class Disk:
    cx: float
    cy: float
    r: float
    score: float  # accumulator strength, larger is better


def fit_disk(image_bgr: np.ndarray) -> Optional[Disk]:
    h, w = image_bgr.shape[:2]
    short_side = min(h, w)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2.0)
    min_r = int(short_side * 0.30)
    max_r = int(short_side * 0.50)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=short_side,  # only one disk per drawing
        param1=120,
        param2=40,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return None
    c = circles[0][0]
    return Disk(float(c[0]), float(c[1]), float(c[2]), 1.0)


def disk_mask(shape: tuple, disk: Disk, shrink: float = 0.98) -> np.ndarray:
    """Return a 0/255 mask of the inside of the disk.

    `shrink<1` pulls the mask slightly inward so the drawn circumference
    itself does not get flagged as ink.
    """
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (int(disk.cx), int(disk.cy)),
               int(disk.r * shrink), 255, -1)
    return m


def overlay(image_bgr: np.ndarray, disk: Disk) -> np.ndarray:
    out = image_bgr.copy()
    cv2.circle(out, (int(disk.cx), int(disk.cy)), int(disk.r),
               (0, 180, 0), 3)
    cv2.drawMarker(out, (int(disk.cx), int(disk.cy)), (0, 0, 255),
                   cv2.MARKER_CROSS, 30, 2)
    return out


def _cli() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    img = cv2.imread(a.image)
    d = fit_disk(img)
    print(d)
    if a.out and d is not None:
        cv2.imwrite(a.out, overlay(img, d))


if __name__ == "__main__":
    _cli()
