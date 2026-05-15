"""Compute physical-ish parameters for each detected spot.

Heliographic latitude/longitude here use the simplest possible projection
(orthographic onto the disk plane). Real Specola work needs P-angle and B0
correction from the observation date — that is a thesis-stage task, not a PoC
task, and is explicitly called out in the email and the README.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import math

from disk_fit import Disk
from ink_segment import SpotDet


@dataclass
class SpotParam:
    cx: float
    cy: float
    area_pix: float
    area_uSH: float
    lat_deg: float
    lon_deg: float


def pixel_to_heliographic(disk: Disk, x: float, y: float) -> tuple[float, float]:
    # Normalised coordinates in the disk plane
    nx = (x - disk.cx) / disk.r
    # Image y grows downward; heliographic latitude grows upward
    ny = -(y - disk.cy) / disk.r
    # rho is the angular distance from disk centre, in radians, via
    # orthographic projection: sin(rho) = r/R_disk
    rho = math.asin(max(-1.0, min(1.0, math.hypot(nx, ny))))
    # Position angle from north (image up = +y_helio); atan2(x, y) gives
    # clockwise-from-north
    pa = math.atan2(nx, ny)
    lat = math.degrees(math.asin(math.cos(rho)
                                  * math.sin(0.0)  # B0 = 0 in PoC
                                  + math.sin(rho)
                                  * math.cos(0.0)
                                  * math.cos(pa)))
    # Heliographic longitude (relative)
    lon = math.degrees(math.atan2(math.sin(rho) * math.sin(pa),
                                  math.cos(rho)))
    return lat, lon


def area_to_uSH(area_pix: float, disk: Disk, x: float, y: float) -> float:
    """Convert pixel area to millionths of the solar hemisphere.

    Foreshortening correction: a spot near the limb covers fewer pixels per
    unit physical area than one at disk centre. cos(rho) is the foreshortening
    factor.
    """
    nx = (x - disk.cx) / disk.r
    ny = (y - disk.cy) / disk.r
    rho = math.asin(max(-1.0, min(1.0, math.hypot(nx, ny))))
    cos_rho = max(1e-3, math.cos(rho))
    disk_area_pix = math.pi * disk.r * disk.r
    # Fraction of visible hemisphere, projected: half-sphere area = 2 * R^2.
    # Projected disk area = pi * R^2. So 1 disk-pixel = 2/pi of hemisphere area
    # per unit foreshortening.
    frac = (area_pix / disk_area_pix) * (2.0 / math.pi) / cos_rho
    return frac * 1e6


def compute(disk: Disk, spots: List[SpotDet]) -> List[SpotParam]:
    out: List[SpotParam] = []
    for s in spots:
        lat, lon = pixel_to_heliographic(disk, s.cx, s.cy)
        u = area_to_uSH(s.area_pix, disk, s.cx, s.cy)
        out.append(SpotParam(s.cx, s.cy, s.area_pix, u, lat, lon))
    return out
