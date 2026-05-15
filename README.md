# LMS-Smart-Monitor… wait, wrong project.
# Sunspot Drawing Analysis — 5-Day PoC

A small proof-of-concept that walks through the three sub-tasks in the USI
*AI for Analysis of Sunspots* thesis proposal (Prof. Kai Hormann / IRSOL
Locarno):

(a) separate the spot drawing from the observer's annotations,
(b) recover each spot's position and area on the solar disk,
(c) group spots.

The point of this repo is **not** to claim a result. It is a 5-day exercise
to internalise the data shape and pipeline structure of the real problem,
so that day one of the thesis itself does not get spent on plumbing.

---

## Why synthetic data

The Specola archive (`specola.ch/archivio.htm`) was not reachable from the
environment this PoC was built in, so `src/synth_data.py` generates 10
plausible-looking drawings: imperfect hand-drawn disk + irregular spot
blobs + handwritten date/initials + a faint ruled grid. Synthetic data
gives the rest of the pipeline a non-trivial input *and* ground truth for
free, which is exactly what is needed at the PoC stage. Real Specola scans
will be the first thing the thesis swaps in.

## Run it

```bash
pip install -r requirements.txt
make demo         # generates 10 drawings, runs full pipeline, writes outputs/
```

Outputs land in `outputs/`:

- `fig_disk.png`, `fig_seg.png`, `fig_group.png` — headline visualisations
- `per_drawing/*.png` — per-image overlays for the first three drawings
- `spots.csv` — one row per detected spot
- `metrics.json`, `metrics_summary.json` — per-image and aggregate metrics

## Pipeline

```
drawing.png
   │
   ├── disk_fit.py        Hough-circle within 30-50% of image short side
   │
   ├── ink_segment.py     adaptive-threshold inside disk mask
   │                      + connected components
   │                      + size / eccentricity / disk-edge filtering
   │
   ├── spot_params.py     μSH area (with foreshortening correction)
   │                      + heliographic lat / lon (orthographic, B0=0)
   │
   ├── group.py           DBSCAN over (lat, lon), eps = 5°
   │
   └── eval.py            disk IoU vs GT
                          + greedy-NN spot matching → P / R
                          + ARI on matched-subset group ids
```

## Limitations (deliberate, called out before they get found)

- **No P-angle / B0 correction.** Latitude is computed against an upright
  disk plane. Real Specola work needs the date-dependent astronomical
  correction. Thesis-stage work.
- **No Zürich / McIntosh morphological classification.** Spots are tagged
  with a flat group id, not a Zürich class. Thesis-stage work.
- **Synthetic data only.** The drawings are not real Specola scans. The
  pipeline is built so the first thing on day one of the thesis is to
  point `data/raw/` at real scans and re-run.
- **DBSCAN on (lat, lon) directly.** Fine at activity latitudes (<= 35°)
  where cos(lat) ≈ 1. Should become great-circle distance in the real
  version.
- **Greedy NN matching in `eval.py`.** Hungarian would be more rigorous —
  but at <50 spots per image the result is identical and the code is
  shorter.

## File layout

```
sunspot-poc/
├── Makefile
├── requirements.txt
├── README.md
├── src/
│   ├── synth_data.py
│   ├── disk_fit.py
│   ├── ink_segment.py
│   ├── spot_params.py
│   ├── group.py
│   ├── eval.py
│   └── run_pipeline.py
├── notebooks/
│   └── 00_walkthrough.ipynb
└── outputs/
    ├── fig_disk.png
    ├── fig_seg.png
    ├── fig_group.png
    ├── spots.csv
    ├── metrics.json
    └── metrics_summary.json
```
