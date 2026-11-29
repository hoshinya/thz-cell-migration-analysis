"""
Horizontal (left-right) migration-speed profile.

Divides the field of view into N_STRIPS full-height vertical strips and
computes the mean instantaneous cell migration speed in each strip — i.e. a
purely horizontal profile to compare speed across the left-right axis.

Speed of one cell-step (frame t -> t+1):
    v = |centroid(t+1) - centroid(t)| * PX_UM / DT_HR    [um/hr]
using drift-corrected centroids (tracks.csv). A step is assigned to the strip
containing the cell's x-position at frame t. Only steps starting at frame
>= START_FRAME are included.

Usage:
    python horizontal_velocity_profile.py --dataset 20260528WH
                                          --start-frame 20 --strips 16

Outputs (results/<dataset>/analysis/):
    horizontal_velocity_profile.png   - 2 panels: strip heatmap on frame + bar chart
    horizontal_velocity_profile.csv   - per-strip table (n, mean, sem)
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

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected2")
DATA = ROOT / "Data"
RESULTS = ROOT / "results"

PX_UM = 1.1
DT_HR = 20.0 / 60.0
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
    ap.add_argument("--end-frame", type=int, default=None,
                    help="last frame index included (inclusive). "
                         "Default: last frame of the dataset.")
    ap.add_argument("--strips", type=int, default=16)
    ap.add_argument("--bg-frame", type=int, default=None)
    args = ap.parse_args()

    ds_dir = RESULTS / args.dataset
    tracks = load_tracks(ds_dir)
    n = args.strips
    sw = IMG_W / n           # strip width (px)
    start = args.start_frame
    last_frame = max(fr for seq in tracks.values() for fr, _, _ in seq)
    end = args.end_frame if args.end_frame is not None else last_frame

    # collect per-strip lists of step speeds (keep all for SEM)
    # a step (fr -> fr+1) is included when start <= fr and fr+1 <= end
    strip_speeds = [[] for _ in range(n)]

    for tid, seq in tracks.items():
        by_fr = {fr: (y, x) for fr, y, x in seq}
        for fr, y, x in seq:
            if fr < start or fr + 1 > end:
                continue
            nxt = by_fr.get(fr + 1)
            if nxt is None:
                continue
            y2, x2 = nxt
            v = np.hypot(y2 - y, x2 - x) * PX_UM / DT_HR
            c = int(x // sw)
            if c < 0: c = 0
            if c >= n: c = n - 1
            strip_speeds[c].append(v)

    counts = np.array([len(s) for s in strip_speeds])
    means = np.array([np.mean(s) if s else np.nan for s in strip_speeds])
    sems = np.array([np.std(s, ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan
                     for s in strip_speeds])
    medians = np.array([np.median(s) if s else np.nan for s in strip_speeds])

    print(f"[{args.dataset}] frames {start}..{end} (dataset last={last_frame}), "
          f"{n} vertical strips ({sw:.0f} px wide, full height)")
    print(f"  total cell-steps: {int(counts.sum()):,}")
    print(f"  strip mean speed range: {np.nanmin(means):.2f} - {np.nanmax(means):.2f} um/hr "
          f"(overall mean {np.nansum(means*counts)/counts.sum():.2f})")
    print("  per-strip (left -> right):")
    for i in range(n):
        print(f"    strip {i:2d}  x={i*sw:4.0f}-{(i+1)*sw:4.0f}px  "
              f"n={counts[i]:5d}  mean={means[i]:5.2f}  sem={sems[i]:.2f}  median={medians[i]:5.2f}")

    # background frame
    bg_idx = args.bg_frame if args.bg_frame is not None else start
    bg_files = sorted([p for p in (DATA / args.dataset).iterdir()
                       if p.suffix.lower() == ".bmp"])
    bg = np.asarray(Image.open(bg_files[bg_idx]).convert("L"))

    # figure: top = strip heatmap on frame, bottom = bar chart
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1.0], hspace=0.18)

    # ---- top: heatmap strips over image ----
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(bg, cmap="gray", extent=[0, IMG_W, IMG_H, 0], alpha=0.55)
    strip_img = means.reshape(1, n)
    vmin = np.nanpercentile(means, 5)
    vmax = np.nanpercentile(means, 95)
    im = ax0.imshow(strip_img, cmap="turbo", extent=[0, IMG_W, IMG_H, 0],
                    alpha=0.55, vmin=vmin, vmax=vmax, aspect="auto",
                    interpolation="nearest")
    for i in range(n + 1):
        ax0.axvline(i * sw, color="white", lw=0.7, alpha=0.6)
    for i in range(n):
        ax0.text((i + 0.5) * sw, IMG_H * 0.5, f"{means[i]:.1f}",
                 ha="center", va="center", fontsize=11, color="white",
                 fontweight="bold")
        ax0.text((i + 0.5) * sw, IMG_H * 0.5 + 60, f"n={counts[i]}",
                 ha="center", va="center", fontsize=7, color="white", alpha=0.85)
    ax0.set_xlim(0, IMG_W); ax0.set_ylim(IMG_H, 0)
    ax0.set_xticks([]); ax0.set_yticks([])
    ax0.set_title(f"{args.dataset} — horizontal speed profile "
                  f"(frames {start}-{end}, {n} full-height strips, bg=frame {bg_idx})",
                  fontsize=13)
    cb = fig.colorbar(im, ax=ax0, fraction=0.025, pad=0.01)
    cb.set_label("mean cell speed [μm/hr]", fontsize=11)

    # ---- bottom: bar chart mean +- SEM ----
    ax1 = fig.add_subplot(gs[1])
    xc = (np.arange(n) + 0.5) * sw
    colors = plt.cm.turbo((means - vmin) / (vmax - vmin + 1e-9))
    ax1.bar(xc, means, width=sw * 0.9, yerr=sems, color=colors,
            edgecolor="black", linewidth=0.5, capsize=3, alpha=0.9)
    ax1.plot(xc, medians, "k--o", ms=4, lw=1.2, alpha=0.7, label="median")
    overall = np.nansum(means * counts) / counts.sum()
    ax1.axhline(overall, color="crimson", ls=":", lw=1.3,
                label=f"overall mean = {overall:.2f}")
    ax1.set_xlim(0, IMG_W)
    ax1.set_xlabel("horizontal position [px]  (left → right)")
    ax1.set_ylabel("mean cell speed [μm/hr]")
    ax1.set_title("Per-strip mean speed ± SEM")
    ax1.grid(True, alpha=0.3, axis="y")
    ax1.legend(fontsize=9)
    # secondary axis: strip index
    ax1b = ax1.twiny()
    ax1b.set_xlim(0, n)
    ax1b.set_xticks(np.arange(n) + 0.5)
    ax1b.set_xticklabels(range(n), fontsize=8)
    ax1b.set_xlabel("strip index", fontsize=9)

    tag = f"f{start:03d}-{end:03d}"
    out_png = ds_dir / "analysis" / f"horizontal_velocity_profile_{tag}.png"
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_png}")

    out_csv = ds_dir / "analysis" / f"horizontal_velocity_profile_{tag}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strip", "x_start_px", "x_end_px", "x_center_px",
                    "n_steps", "mean_umh", "sem_umh", "median_umh"])
        for i in range(n):
            w.writerow([i, f"{i*sw:.1f}", f"{(i+1)*sw:.1f}", f"{(i+0.5)*sw:.1f}",
                        int(counts[i]),
                        f"{means[i]:.3f}", f"{sems[i]:.3f}", f"{medians[i]:.3f}"])
    print(f"  wrote {out_csv}")


if __name__ == "__main__":
    main()
