"""
Sector-based cell migration speed heatmap.

Divides the field of view into a GRID_COLS x GRID_ROWS grid of rectangular
sectors and, for each sector, computes the mean instantaneous migration speed
of all cell-steps whose starting position falls in that sector. The result is
rendered as a colour map overlaid on a representative frame.

Speed of one cell-step (frame t -> t+1):
    v = |centroid(t+1) - centroid(t)| * PX_UM / DT_HR    [um/hr]
using drift-corrected centroids (tracks.csv). A step is assigned to the sector
containing the cell's position at frame t. Only steps starting at frame
>= START_FRAME are included.

Usage:
    python sector_velocity_heatmap.py --dataset 20260528WH --start-frame 20
                                       [--cols 16 --rows 9]

Outputs (results/<dataset>/analysis/):
    sector_velocity_heatmap.png        - heatmap overlaid on a frame + grid + values
    sector_velocity_heatmap.csv        - per-sector table
"""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected2")
DATA = ROOT / "Data"
RESULTS = ROOT / "results"

PX_UM = 1.1
DT_HR = 20.0 / 60.0   # 20-min cadence
IMG_H, IMG_W = 1080, 1920


def load_tracks(ds_dir: Path):
    tracks = defaultdict(list)
    with open(ds_dir / "tracks" / "tracks.csv") as f:
        next(f)
        for line in f:
            tid, fr, _lbl, y, x, _a = line.strip().split(",")
            tracks[int(tid)].append((int(fr), float(y), float(x)))
    for tid in tracks:
        tracks[tid].sort(key=lambda r: r[0])
    return tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="20260528WH")
    ap.add_argument("--start-frame", type=int, default=20)
    ap.add_argument("--cols", type=int, default=16)
    ap.add_argument("--rows", type=int, default=9)
    ap.add_argument("--bg-frame", type=int, default=None,
                    help="frame index used as background image (default: start-frame)")
    args = ap.parse_args()

    ds_dir = RESULTS / args.dataset
    tracks = load_tracks(ds_dir)
    cols, rows = args.cols, args.rows
    sw = IMG_W / cols   # sector width  (px)
    sh = IMG_H / rows   # sector height (px)
    start = args.start_frame

    # accumulate per-sector speed sums
    speed_sum = np.zeros((rows, cols), dtype=np.float64)
    speed_cnt = np.zeros((rows, cols), dtype=np.int64)
    n_steps_total = 0

    for tid, seq in tracks.items():
        # build frame -> (y,x) for quick consecutive lookup
        by_fr = {fr: (y, x) for fr, y, x in seq}
        for fr, y, x in seq:
            if fr < start:
                continue
            nxt = by_fr.get(fr + 1)
            if nxt is None:
                continue
            y2, x2 = nxt
            v = np.hypot(y2 - y, x2 - x) * PX_UM / DT_HR  # um/hr
            # sector of the starting position
            c = int(x // sw); r = int(y // sh)
            if c < 0: c = 0
            if c >= cols: c = cols - 1
            if r < 0: r = 0
            if r >= rows: r = rows - 1
            speed_sum[r, c] += v
            speed_cnt[r, c] += 1
            n_steps_total += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_speed = np.where(speed_cnt > 0, speed_sum / speed_cnt, np.nan)

    last_frame = max(fr for seq in tracks.values() for fr, _, _ in seq)
    print(f"[{args.dataset}] frames {start}..{last_frame}, "
          f"{cols}x{rows} sectors ({sw:.0f}x{sh:.0f} px each)")
    print(f"  total cell-steps used: {n_steps_total:,}")
    valid = mean_speed[~np.isnan(mean_speed)]
    print(f"  sector mean speed: min={valid.min():.2f}, max={valid.max():.2f}, "
          f"median={np.median(valid):.2f} um/hr")
    empty = int(np.isnan(mean_speed).sum())
    if empty:
        print(f"  empty sectors (no cells): {empty}/{rows*cols}")

    # --- background frame ---
    bg_idx = args.bg_frame if args.bg_frame is not None else start
    bg_files = sorted([p for p in (DATA / args.dataset).iterdir()
                       if p.suffix.lower() == ".bmp"])
    bg = np.asarray(Image.open(bg_files[bg_idx]).convert("L"))

    # --- figure ---
    fig, ax = plt.subplots(1, 1, figsize=(16, 9.6))
    ax.imshow(bg, cmap="gray", extent=[0, IMG_W, IMG_H, 0], alpha=0.55)

    vmin = np.nanpercentile(mean_speed, 5)
    vmax = np.nanpercentile(mean_speed, 95)
    im = ax.imshow(mean_speed, cmap="turbo", extent=[0, IMG_W, IMG_H, 0],
                   alpha=0.6, vmin=vmin, vmax=vmax, interpolation="nearest",
                   aspect="auto")

    # grid lines + per-sector annotations
    for c in range(cols + 1):
        ax.axvline(c * sw, color="white", lw=0.6, alpha=0.5)
    for r in range(rows + 1):
        ax.axhline(r * sh, color="white", lw=0.6, alpha=0.5)
    for r in range(rows):
        for c in range(cols):
            if speed_cnt[r, c] == 0:
                txt = "-"
            else:
                txt = f"{mean_speed[r, c]:.1f}"
            ax.text((c + 0.5) * sw, (r + 0.5) * sh, txt,
                    ha="center", va="center", fontsize=8, color="white",
                    fontweight="bold")

    ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{args.dataset} — sector mean migration speed "
                 f"(frames {start}-{last_frame}, {cols}x{rows} grid, "
                 f"background = frame {bg_idx})", fontsize=13)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("mean cell speed [μm/hr]", fontsize=11)

    out_png = ds_dir / "analysis" / "sector_velocity_heatmap.png"
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_png}")

    # --- CSV ---
    out_csv = ds_dir / "analysis" / "sector_velocity_heatmap.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sector_row", "sector_col", "x_center_px", "y_center_px",
                    "n_steps", "mean_speed_umh"])
        for r in range(rows):
            for c in range(cols):
                w.writerow([r, c, f"{(c+0.5)*sw:.1f}", f"{(r+0.5)*sh:.1f}",
                            int(speed_cnt[r, c]),
                            f"{mean_speed[r, c]:.3f}" if speed_cnt[r, c] else ""])
    print(f"  wrote {out_csv}")


if __name__ == "__main__":
    main()
