"""Run the full pipeline end-to-end over every image in data/raw."""
from __future__ import annotations
import csv
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Local imports
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from disk_fit import fit_disk, overlay as disk_overlay
from ink_segment import segment, overlay as seg_overlay
from spot_params import compute
from group import group as group_spots
from eval import evaluate, load_gt


def _viz_disk(img, disk, gt, save):
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ax[0].imshow(rgb)
    ax[0].set_title("input drawing")
    ax[0].axis("off")
    over = disk_overlay(img, disk)
    cv2.circle(over, (int(gt["disk_cx"]), int(gt["disk_cy"])),
               int(gt["disk_r"]), (255, 140, 0), 2)
    ax[1].imshow(cv2.cvtColor(over, cv2.COLOR_BGR2RGB))
    ax[1].set_title("fit (green) vs gt (orange)")
    ax[1].axis("off")
    plt.tight_layout()
    plt.savefig(save, dpi=140)
    plt.close(fig)


def _viz_segmentation(img, spots, save):
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax[0].set_title("input")
    ax[0].axis("off")
    over = seg_overlay(img, spots)
    ax[1].imshow(cv2.cvtColor(over, cv2.COLOR_BGR2RGB))
    ax[1].set_title(f"{len(spots)} candidate spots")
    ax[1].axis("off")
    plt.tight_layout()
    plt.savefig(save, dpi=140)
    plt.close(fig)


def _viz_grouping(img, disk, spots, params, labels, save):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    n_groups = len(set(labels)) if labels else 0
    cmap = plt.get_cmap("tab10")
    for s, p, lab in zip(spots, params, labels):
        color = cmap(lab % 10) if lab >= 0 else (0.3, 0.3, 0.3, 1.0)
        circ = plt.Circle((s.cx, s.cy), 18, fill=False,
                          edgecolor=color, linewidth=2.2)
        ax.add_patch(circ)
        ax.text(s.cx + 22, s.cy - 22, f"g{lab}",
                color=color, fontsize=9, weight="bold")
    ax.set_title(f"grouping: {n_groups} group(s), {len(spots)} spot(s)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save, dpi=140)
    plt.close(fig)


def main() -> int:
    raw = Path("data/raw")
    gt_dir = Path("data/ground_truth")
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    (out / "per_drawing").mkdir(exist_ok=True)

    metrics_rows = []
    csv_rows = []
    drawings = sorted(raw.glob("*.png"))
    print(f"Processing {len(drawings)} drawings ...")

    for k, ipath in enumerate(drawings):
        did = ipath.stem
        img = cv2.imread(str(ipath))
        if img is None:
            print(f"  ! skip {did}: cannot read")
            continue
        disk = fit_disk(img)
        if disk is None:
            print(f"  ! skip {did}: disk fit failed")
            continue
        spots = segment(img, disk)
        params = compute(disk, spots)
        labels = group_spots(params)
        gt = load_gt(gt_dir, did)
        m = evaluate(did, img.shape, gt, disk, params, labels)
        metrics_rows.append(asdict(m))
        for s, p, lab in zip(spots, params, labels):
            csv_rows.append({
                "drawing_id": did,
                "cx": round(s.cx, 1),
                "cy": round(s.cy, 1),
                "area_pix": round(s.area_pix, 1),
                "area_uSH": round(p.area_uSH, 1),
                "lat_deg": round(p.lat_deg, 2),
                "lon_deg": round(p.lon_deg, 2),
                "group_id": int(lab),
            })
        # Only save dense visualisations for the first 3 drawings; saves IO
        if k < 3:
            _viz_disk(img, disk, gt, out / "per_drawing" / f"{did}_disk.png")
            _viz_segmentation(img, spots,
                              out / "per_drawing" / f"{did}_seg.png")
            _viz_grouping(img, disk, spots, params, labels,
                          out / "per_drawing" / f"{did}_group.png")
        print(f"  [{k+1}/{len(drawings)}] {did}: "
              f"disk_iou={m.disk_iou:.3f} P={m.precision:.2f} "
              f"R={m.recall:.2f} ARI={m.grouping_ari:.2f} "
              f"(true={m.n_true}, pred={m.n_pred})")

    # Write spots.csv
    with open(out / "spots.csv", "w", newline="") as f:
        if csv_rows:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    # Write metrics
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics_rows, f, indent=2)

    # Aggregate
    def _safe_mean(xs):
        xs = [x for x in xs if x == x]
        return float(np.mean(xs)) if xs else float("nan")

    agg = {
        "n_drawings": len(metrics_rows),
        "mean_disk_iou": _safe_mean([m["disk_iou"] for m in metrics_rows]),
        "mean_precision": _safe_mean([m["precision"] for m in metrics_rows]),
        "mean_recall": _safe_mean([m["recall"] for m in metrics_rows]),
        "mean_ari": _safe_mean([m["grouping_ari"] for m in metrics_rows]),
        "total_spots_true": sum(m["n_true"] for m in metrics_rows),
        "total_spots_pred": sum(m["n_pred"] for m in metrics_rows),
    }
    with open(out / "metrics_summary.json", "w") as f:
        json.dump(agg, f, indent=2)

    print("\n=== Summary ===")
    print(json.dumps(agg, indent=2))

    # Copy the headline three figures to outputs root for the email
    import shutil
    first = drawings[0].stem if drawings else None
    if first:
        for tag in ("disk", "seg", "group"):
            src = out / "per_drawing" / f"{first}_{tag}.png"
            if src.exists():
                shutil.copy(src, out / f"fig_{tag}.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
