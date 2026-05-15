"""Evaluation against synthetic ground truth.

Three metrics, kept deliberately simple:
  - disk_iou: IoU of fitted vs true disk masks (rasterised)
  - spot_precision / spot_recall: a detection is a TP if its centroid is
    within `tol` pixels of a true spot centre (no IoU on shape because the
    synthetic blobs are irregular and not rectangular)
  - grouping_ari: Adjusted Rand Index between predicted and true group ids
    over matched spots only
"""
from __future__ import annotations
from pathlib import Path
import json
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from sklearn.metrics import adjusted_rand_score

from disk_fit import Disk
from spot_params import SpotParam


@dataclass
class Metrics:
    drawing_id: str
    disk_iou: float
    precision: float
    recall: float
    grouping_ari: float
    n_true: int
    n_pred: int


def _disk_iou(shape, gt: dict, pred: Disk) -> float:
    h, w = shape[:2]
    a = np.zeros((h, w), np.uint8)
    b = np.zeros((h, w), np.uint8)
    cv2.circle(a, (int(gt["disk_cx"]), int(gt["disk_cy"])),
               int(gt["disk_r"]), 1, -1)
    cv2.circle(b, (int(pred.cx), int(pred.cy)),
               int(pred.r), 1, -1)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / max(1, union)


def _match(true_pts: np.ndarray, pred_pts: np.ndarray,
           tol: float) -> list[tuple[int, int]]:
    """Greedy nearest-neighbour matching with a distance cap.

    Tiny enough for our scale (a few dozen spots max) — no Hungarian needed.
    """
    pairs: list[tuple[int, int]] = []
    used_t, used_p = set(), set()
    if len(true_pts) == 0 or len(pred_pts) == 0:
        return pairs
    d = np.linalg.norm(true_pts[:, None] - pred_pts[None, :], axis=2)
    while True:
        # mask used rows/cols
        masked = d.copy()
        for ti in used_t:
            masked[ti] = np.inf
        for pi in used_p:
            masked[:, pi] = np.inf
        if not np.isfinite(masked).any():
            break
        ti, pi = np.unravel_index(np.argmin(masked), masked.shape)
        if masked[ti, pi] > tol:
            break
        pairs.append((int(ti), int(pi)))
        used_t.add(int(ti))
        used_p.add(int(pi))
    return pairs


def evaluate(drawing_id: str, shape: tuple, gt: dict, disk: Disk,
             pred_spots: List[SpotParam], pred_groups: list[int],
             tol: float = 20.0) -> Metrics:
    diou = _disk_iou(shape, gt, disk)
    true_spots = gt["spots"]
    tp = np.array([[s["x"], s["y"]] for s in true_spots], np.float32) \
        if true_spots else np.empty((0, 2), np.float32)
    pp = np.array([[s.cx, s.cy] for s in pred_spots], np.float32) \
        if pred_spots else np.empty((0, 2), np.float32)
    pairs = _match(tp, pp, tol)
    n_match = len(pairs)
    prec = n_match / max(1, len(pp))
    rec = n_match / max(1, len(tp))
    # Group ARI on matched subset
    if n_match >= 2:
        t_groups = [true_spots[t]["group_id"] for t, _ in pairs]
        p_groups = [pred_groups[p] for _, p in pairs]
        ari = float(adjusted_rand_score(t_groups, p_groups))
    else:
        ari = float("nan")
    return Metrics(drawing_id, diou, prec, rec, ari,
                   n_true=len(tp), n_pred=len(pp))


def load_gt(gt_dir: Path, drawing_id: str) -> dict:
    with open(gt_dir / f"{drawing_id}.json") as f:
        return json.load(f)
