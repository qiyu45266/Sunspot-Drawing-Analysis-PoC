"""
Generate Specola-style synthetic sunspot drawings.

Why synthetic: the live archivio.specola.ch scans cannot be downloaded in this
sandboxed PoC environment. The point of this generator is to give every other
module a non-trivial, semi-realistic input — paper texture, an imperfect drawn
disk, irregular spot blobs, and handwriting-like marks outside the disk.

Ground truth is stored alongside each image as a JSON file so the evaluation
module has true positions and the disk parameters without manual labelling.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SpotGT:
    x: float
    y: float
    r: float
    group_id: int


@dataclass
class DrawingGT:
    drawing_id: str
    disk_cx: float
    disk_cy: float
    disk_r: float
    spots: list


def _paper_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = np.full((h, w, 3), 245, np.uint8)
    noise = rng.normal(0, 4, (h, w, 3))
    base = np.clip(base.astype(np.float32) + noise, 200, 255).astype(np.uint8)
    for _ in range(rng.integers(2, 6)):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        rr = rng.integers(40, 200)
        overlay = base.copy()
        cv2.circle(overlay, (cx, cy), rr, (235, 230, 220), -1)
        alpha = 0.15
        base = cv2.addWeighted(overlay, alpha, base, 1 - alpha, 0)
    return base


def _draw_disk(img: np.ndarray, cx: int, cy: int, r: int,
               rng: np.random.Generator) -> None:
    # Imperfect hand-drawn circle: jitter along the circumference
    pts = []
    for theta in np.linspace(0, 2 * math.pi, 360, endpoint=False):
        jitter = rng.normal(0, 1.2)
        rr = r + jitter
        x = int(cx + rr * math.cos(theta))
        y = int(cy + rr * math.sin(theta))
        pts.append((x, y))
    pts = np.array(pts, np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], isClosed=True, color=(40, 40, 50),
                  thickness=2, lineType=cv2.LINE_AA)


def _draw_spot(img: np.ndarray, cx: int, cy: int, r: int,
               rng: np.random.Generator) -> None:
    # Irregular blob: a few overlapping ellipses
    n = rng.integers(2, 5)
    for _ in range(n):
        dx, dy = rng.integers(-r // 2, r // 2 + 1, size=2)
        ax = max(2, int(r + rng.normal(0, r * 0.2)))
        ay = max(2, int(r + rng.normal(0, r * 0.2)))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(img, (cx + int(dx), cy + int(dy)), (ax, ay),
                    angle, 0, 360, (25, 25, 35), -1, lineType=cv2.LINE_AA)


def _draw_grid(img: np.ndarray, cx: int, cy: int, r: int) -> None:
    # Faint coordinate grid: a few parallel chords. Mimics ruled-paper guides
    # that observers draw on the disk.
    color = (180, 180, 195)
    for k in (-0.6, -0.3, 0.0, 0.3, 0.6):
        y = int(cy + k * r)
        dx = int(math.sqrt(max(0, r * r - (y - cy) ** 2)))
        cv2.line(img, (cx - dx, y), (cx + dx, y), color, 1, cv2.LINE_AA)
    for k in (-0.6, -0.3, 0.0, 0.3, 0.6):
        x = int(cx + k * r)
        dy = int(math.sqrt(max(0, r * r - (x - cx) ** 2)))
        cv2.line(img, (x, cy - dy), (x, cy + dy), color, 1, cv2.LINE_AA)


def _draw_handwriting(img: np.ndarray, h: int, w: int, cx: int, cy: int,
                      r: int, rng: np.random.Generator) -> None:
    font = cv2.FONT_HERSHEY_SCRIPT_COMPLEX
    # Date in top-right
    date = f"{rng.integers(1880, 2024)}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
    cv2.putText(img, date, (w - 320, 60), font, 1.0, (60, 50, 90), 2,
                cv2.LINE_AA)
    # Observer initials bottom-left
    inits = "".join(rng.choice(list("ABCDEFGHIKLMNOPRSTW"), size=2))
    cv2.putText(img, inits, (40, h - 40), font, 1.4, (70, 50, 80), 2,
                cv2.LINE_AA)
    # A few index numbers near the disk edge
    for _ in range(rng.integers(2, 6)):
        ang = float(rng.uniform(0, 2 * math.pi))
        rr = r + rng.integers(30, 90)
        tx = int(cx + rr * math.cos(ang))
        ty = int(cy + rr * math.sin(ang))
        if 0 <= tx < w - 30 and 0 <= ty < h - 10:
            cv2.putText(img, str(rng.integers(1, 99)), (tx, ty),
                        font, 0.7, (80, 60, 90), 2, cv2.LINE_AA)


def _sample_spots(cx: int, cy: int, r: int,
                  rng: np.random.Generator) -> list[SpotGT]:
    # Density profile: most images have a few clustered spots + occasional
    # isolated ones. Make ~30% of images have 0-1 spots (quiet sun).
    regime = rng.choice(["quiet", "moderate", "active"], p=[0.3, 0.4, 0.3])
    if regime == "quiet":
        n_groups, group_size = rng.integers(0, 2), (1, 2)
    elif regime == "moderate":
        n_groups, group_size = rng.integers(1, 3), (1, 4)
    else:
        n_groups, group_size = rng.integers(2, 5), (2, 7)
    spots: list[SpotGT] = []
    gid = 0
    for _ in range(int(n_groups)):
        # Group centre on the disk (uniform on a smaller concentric disk)
        rho = rng.uniform(0, 0.8 * r)
        phi = rng.uniform(0, 2 * math.pi)
        gcx = cx + rho * math.cos(phi)
        gcy = cy + rho * math.sin(phi)
        gsz = int(rng.integers(group_size[0], group_size[1] + 1))
        for _ in range(gsz):
            # Member spot within a small radius of the group centre
            dx = rng.normal(0, r * 0.04)
            dy = rng.normal(0, r * 0.04)
            sx, sy = gcx + dx, gcy + dy
            # Keep inside the disk
            if (sx - cx) ** 2 + (sy - cy) ** 2 > (0.95 * r) ** 2:
                continue
            sr = float(rng.integers(4, 14))
            spots.append(SpotGT(float(sx), float(sy), sr, gid))
        gid += 1
    return spots


def generate(out_dir: Path, n: int = 10, seed: int = 7) -> list[DrawingGT]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = out_dir.parent / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    records: list[DrawingGT] = []
    for i in range(n):
        h, w = 1400, 1800
        img = _paper_background(h, w, rng)
        # Disk centre — wander slightly off-centre to mimic hand-drawn page
        cx = int(w / 2 + rng.normal(0, 40))
        cy = int(h / 2 + rng.normal(0, 30))
        r = int(min(h, w) * 0.36 + rng.normal(0, 15))
        # Order matters: grid first (faint), then spots, then disk outline,
        # then handwriting last so it overlays everything.
        if rng.random() < 0.6:
            _draw_grid(img, cx, cy, r)
        spots = _sample_spots(cx, cy, r, rng)
        for s in spots:
            _draw_spot(img, int(s.x), int(s.y), int(s.r), rng)
        _draw_disk(img, cx, cy, r, rng)
        _draw_handwriting(img, h, w, cx, cy, r, rng)
        # Mild paper warp via affine transform
        if rng.random() < 0.4:
            M = cv2.getRotationMatrix2D((w / 2, h / 2),
                                        float(rng.uniform(-2, 2)), 1.0)
            img = cv2.warpAffine(img, M, (w, h),
                                 borderValue=(245, 245, 245))
        did = f"synth_{i:03d}"
        cv2.imwrite(str(out_dir / f"{did}.png"), img)
        rec = DrawingGT(did, float(cx), float(cy), float(r),
                        [asdict(s) for s in spots])
        with open(gt_dir / f"{did}.json", "w") as f:
            json.dump(asdict(rec), f, indent=2)
        records.append(rec)
    # Manifest
    with open(out_dir.parent / "manifest.csv", "w") as f:
        f.write("drawing_id,n_spots,n_groups\n")
        for r_ in records:
            spots = r_.spots
            groups = {s["group_id"] for s in spots}
            f.write(f"{r_.drawing_id},{len(spots)},{len(groups)}\n")
    return records


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    records = generate(Path(args.out), n=args.n, seed=args.seed)
    print(f"Generated {len(records)} drawings to {args.out}")


if __name__ == "__main__":
    main()
