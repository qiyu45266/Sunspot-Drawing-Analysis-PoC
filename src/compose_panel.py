"""Compose a single 1x3 pipeline-overview panel.

Re-renders the three stages on the same input image so all three panels have
identical aspect ratio and consistent styling (no internal titles, no double
sub-panels), then lays them out left-to-right as (a) / (b) / (c).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from disk_fit import fit_disk, Disk
from ink_segment import segment
from spot_params import compute
from group import group as group_spots
from eval import load_gt


def _draw_drawing(ax, rgb):
    ax.imshow(rgb)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _panel_a(ax, rgb, spots):
    _draw_drawing(ax, rgb)
    for s in spots:
        x, y, w, h = s.bbox
        ax.add_patch(Rectangle((x, y), w, h, fill=False,
                               edgecolor="#cc0033", linewidth=1.8))


def _panel_b(ax, rgb, disk, gt):
    _draw_drawing(ax, rgb)
    ax.add_patch(Circle((disk.cx, disk.cy), disk.r, fill=False,
                        edgecolor="#1aa84a", linewidth=2.5))
    ax.add_patch(Circle((gt["disk_cx"], gt["disk_cy"]), gt["disk_r"],
                        fill=False, edgecolor="#ff8800", linewidth=1.8,
                        linestyle="--"))
    ax.plot(disk.cx, disk.cy, marker="x", color="#1aa84a",
            markersize=12, markeredgewidth=2.5)


def _panel_c(ax, rgb, spots, labels):
    _draw_drawing(ax, rgb)
    cmap = plt.get_cmap("tab10")
    seen = set()
    for s, lab in zip(spots, labels):
        color = cmap(lab % 10) if lab >= 0 else (0.3, 0.3, 0.3, 1.0)
        ax.add_patch(Circle((s.cx, s.cy), 22, fill=False,
                            edgecolor=color, linewidth=2.2))
        if lab not in seen:
            ax.text(s.cx + 26, s.cy - 26, f"g{lab}",
                    color=color, fontsize=9, weight="bold")
            seen.add(lab)


def compose(drawing_id: str, raw_dir: Path, gt_dir: Path,
            out_path: Path) -> None:
    ipath = raw_dir / f"{drawing_id}.png"
    img = cv2.imread(str(ipath))
    if img is None:
        print(f"!! cannot read {ipath}", file=sys.stderr)
        sys.exit(1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    disk = fit_disk(img)
    spots = segment(img, disk)
    params = compute(disk, spots)
    labels = group_spots(params)
    gt = load_gt(gt_dir, drawing_id)
    n_groups = len({lab for lab in labels if lab >= 0})

    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    _panel_a(axes[0], rgb, spots)
    _panel_b(axes[1], rgb, disk, gt)
    _panel_c(axes[2], rgb, spots, labels)

    titles = [
        ("(a)  spot / annotation separation",
         f"{len(spots)} candidate components after disk-mask "
         "+ adaptive threshold + size & shape filter"),
        ("(b)  disk fit  →  position & area",
         "Hough fit (green) vs ground truth (orange dashed); "
         "centre marks the heliographic origin"),
        ("(c)  grouping",
         f"DBSCAN on heliographic (lat, lon), eps = 5°  →  "
         f"{n_groups} group(s)"),
    ]
    for ax, (t, s) in zip(axes, titles):
        ax.set_title(t, fontsize=15, weight="bold", pad=10, loc="center")
        ax.text(0.5, -0.045, s, transform=ax.transAxes, ha="center",
                va="top", fontsize=10.5, color="#555", style="italic")

    fig.suptitle(
        "Sunspot Drawing Analysis  —  5-day PoC pipeline overview",
        fontsize=17, weight="bold", y=0.995,
    )
    fig.text(
        0.5, 0.025,
        "mean over 10 drawings:    disk IoU = 0.99      "
        "spot  P / R = 0.42 / 0.50      grouping ARI = 0.63",
        ha="center", fontsize=12, color="#222",
        family="monospace",
    )
    plt.tight_layout(rect=(0, 0.045, 1, 0.96))
    plt.savefig(out_path, dpi=160, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drawing-id", default="synth_002")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--gt", default="data/ground_truth")
    ap.add_argument("--out", default="outputs/fig_pipeline_overview.png")
    a = ap.parse_args()
    compose(a.drawing_id, Path(a.raw), Path(a.gt), Path(a.out))


if __name__ == "__main__":
    main()
