"""
Stage drift correction utilities.

This module is the canonical place for the (a) measurement and (b) application
of microscope-stage drift in the wound-healing pipeline.  It is invoked from
`pipeline.run_dataset` between segmentation and tracking.

Approach:
  1. Measure rigid translation between consecutive raw frames via OpenCV
     phaseCorrelate (sub-pixel).
  2. Compute cumulative drift cum[t] = sum_{i=1..t} step[i].
  3. Apply correction to centroids:  y_corr = y - cum_dy[t],
                                       x_corr = x - cum_dx[t]
     so that all positions are expressed in the reference frame of frame 0.
  4. Save:
       drift_log.csv                          - per-frame drift table
       all_frames/centroids_drift_corrected.csv - corrected centroids
     and overwrite `all_frames/centroids.csv` with the corrected version so
     downstream code sees corrected coordinates by default.  The raw
     centroids are kept as `centroids_raw.csv`.

Why correct centroids rather than re-segment registered images:
  - Segmentation is per-frame and is not affected by inter-frame drift —
    only cross-frame analyses (tracking, leading-edge distance, division
    detection) are.
  - Re-segmenting registered images would also need re-running Cellpose
    (≥ 3 min on GPU).  Correcting centroids is < 1 s.
  - Wound area is computed per-frame from the per-frame mask, so it is
    drift-invariant as well.
"""
from __future__ import annotations
import csv
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
import cv2


def measure_drift_frames(input_dir: Path, *, use_clahe: bool = True,
                          clahe_clip: float = 2.5, clahe_tile: int = 16):
    """Return list[(frame, dx_step, dy_step, dx_cum, dy_cum, peak)] starting
    with (0, 0, 0, 0, 0, 1).  CLAHE is applied for robustness against
    non-uniform illumination — the phase-correlation peak is sharper."""
    files = sorted([p for p in input_dir.iterdir()
                    if p.suffix.lower() in (".bmp", ".tif", ".tiff", ".png", ".jpg", ".jpeg")])
    if not files:
        raise FileNotFoundError(f"no images in {input_dir}")
    clahe = cv2.createCLAHE(clipLimit=clahe_clip,
                            tileGridSize=(clahe_tile, clahe_tile)) if use_clahe else None
    rows = [(0, 0.0, 0.0, 0.0, 0.0, 1.0)]
    dx_cum = dy_cum = 0.0
    prev = None
    for i, p in enumerate(files):
        img = np.asarray(Image.open(p).convert("L"))
        if clahe is not None:
            img = clahe.apply(img)
        f = np.float32(img)
        if i == 0:
            prev = f
            continue
        (dx, dy), peak = cv2.phaseCorrelate(prev, f)
        dx_cum += dx
        dy_cum += dy
        rows.append((i, float(dx), float(dy), float(dx_cum), float(dy_cum), float(peak)))
        prev = f
    return rows


def write_drift_log(rows, csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "dx_step_px", "dy_step_px",
                    "dx_cum_px", "dy_cum_px", "phase_corr_peak"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:+.4f}", f"{r[2]:+.4f}",
                        f"{r[3]:+.4f}", f"{r[4]:+.4f}", f"{r[5]:.4f}"])


def correct_centroids(centroids_csv: Path, drift_rows, *, backup: bool = True):
    """Apply drift correction in place.

    Reads `centroids.csv`, subtracts the cumulative drift at each frame from
    the (y, x) columns, and writes back:
      - centroids.csv               : drift-corrected (replaces the raw)
      - centroids_raw.csv           : the original raw centroids (backup)
      - centroids_drift_corrected.csv : explicit alias of the corrected file
    """
    # drift map: frame -> (dx_cum, dy_cum)
    drift = {r[0]: (r[3], r[4]) for r in drift_rows}

    raw_rows = []
    with open(centroids_csv) as f:
        header = next(f).strip()
        for line in f:
            raw_rows.append(line.strip().split(","))

    if backup:
        backup_path = centroids_csv.with_name("centroids_raw.csv")
        if not backup_path.exists():
            shutil.copy2(centroids_csv, backup_path)

    corrected = []
    for r in raw_rows:
        fr = int(r[0])
        y = float(r[2]); x = float(r[3])
        dx, dy = drift.get(fr, (0.0, 0.0))
        y_corr = y - dy
        x_corr = x - dx
        corrected.append([r[0], r[1], f"{y_corr:.3f}", f"{x_corr:.3f}", r[4]])

    with open(centroids_csv, "w", newline="") as f:
        f.write(header + "\n")
        for r in corrected:
            f.write(",".join(r) + "\n")
    shutil.copy2(centroids_csv, centroids_csv.with_name("centroids_drift_corrected.csv"))


def run_drift_correction(input_dir: Path, seg_dir: Path, *, use_clahe: bool = True):
    """Driver: measure drift on input_dir, save log under seg_dir, and
    rewrite seg_dir/centroids.csv with corrected coordinates."""
    drift_rows = measure_drift_frames(input_dir, use_clahe=use_clahe)
    log_path = seg_dir.parent / "drift_log.csv"  # store at dataset root
    write_drift_log(drift_rows, log_path)
    # apply to centroids
    centroids_csv = seg_dir / "centroids.csv"
    if centroids_csv.exists():
        correct_centroids(centroids_csv, drift_rows)
    # quick summary print
    final = drift_rows[-1]
    mag = float(np.hypot(final[3], final[4]))
    print(f"  drift correction applied: final cumulative ({final[3]:+.2f}, {final[4]:+.2f}) px,  "
          f"|cum|={mag:.2f} px ({mag * 1.1:.2f} um)")
    return drift_rows
