"""
Publication trajectory figure: all analysed cells (FULL_SPAN, event-free) within
the 0.8-mm ROI, overlaid on the first and last frames.

Same layout as leading_edge_trajectories.png but for every analysed cell (no
leading-edge 10% filter), with the 0.8-mm ROI circle drawn explicitly and at
publication resolution (300 dpi PNG + vector PDF).

Usage:  python make_trajectory_figure.py [DATASET]   (default 20260528WH)
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace")
V2 = ROOT / "analysis_drift_corrected2"
V1 = ROOT / "analysis_drift_corrected"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

DS = sys.argv[1] if len(sys.argv) > 1 else "20260528WH"
PX_UM = 1.1
IMG_W, IMG_H = 1920, 1080
CX, CY = IMG_W / 2.0, IMG_H / 2.0
ROI_PX = 0.8 * 1000.0 / PX_UM      # 727.3 px
NETMAX = 150.0                      # colour scale max (µm net displacement)

plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans",
                     "svg.fonttype": "none"})


def load_tracks_meta(ds):
    tracks = {}
    with open(V2 / "results" / ds / "tracks" / "tracks.csv") as f:
        next(f)
        for line in f:
            tid, fr, _, y, x, _ = line.strip().split(",")
            tracks.setdefault(int(tid), []).append((int(fr), float(y), float(x)))
    for tid in tracks:
        tracks[tid].sort()
    meta = {}
    with open(V2 / "results" / ds / "tracks" / "tracks_meta.csv") as f:
        for r in csv.DictReader(f):
            meta[int(r["track_id"])] = r
    return tracks, meta


def main():
    tracks, meta = load_tracks_meta(DS)
    last_frame = max(int(m["last_frame"]) for m in meta.values())
    # FULL_SPAN, event-free = the cells used in the per-cell velocity analysis
    full = [tid for tid, m in meta.items()
            if int(m["first_frame"]) == 0 and int(m["last_frame"]) == last_frame
            and m["has_event"] == "False"]

    files = sorted((V1 / "Data" / DS).glob("*.bmp"))
    raw0 = np.asarray(Image.open(files[0]).convert("L"))
    rawL = np.asarray(Image.open(files[-1]).convert("L"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    titles = [f"start (frame 0)", f"end (frame {last_frame}, {last_frame*20/60:.1f} h)"]
    for ax, raw, ttl in zip(axes, [raw0, rawL], titles):
        lo, hi = np.percentile(raw, [2, 99])
        ax.imshow(raw, cmap="gray", vmin=lo, vmax=hi, alpha=0.6)
        ax.add_patch(Circle((CX, CY), ROI_PX, fill=False, ec="cyan", lw=1.8,
                            ls="--", alpha=0.9))
        ax.set_title(ttl, fontsize=12)
        ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0)
        ax.set_xticks([]); ax.set_yticks([])

    cmap = plt.cm.plasma
    for tid in full:
        seq = tracks[tid]
        ys = np.array([r[1] for r in seq]); xs = np.array([r[2] for r in seq])
        if len(ys) < 2:
            continue
        net = np.hypot(ys[-1] - ys[0], xs[-1] - xs[0]) * PX_UM
        col = cmap(min(net / NETMAX, 1.0))
        for ax in axes:
            ax.plot(xs, ys, "-", lw=0.8, color=col, alpha=0.85)
        axes[0].plot(xs[0], ys[0], "s", ms=3.2, color=col, mec="white", mew=0.4)
        axes[1].plot(xs[-1], ys[-1], "o", ms=3.2, color=col, mec="white", mew=0.4)

    sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, NETMAX), cmap=cmap); sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, fraction=0.020, pad=0.01, location="right", shrink=0.85)
    cb.set_label("net displacement [µm]", fontsize=11)
    fig.suptitle(f"{DS} — analysed cells within 0.8-mm ROI "
                 f"(FULL_SPAN, n={len(full)})", fontsize=13, y=1.02)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_trajectories_{DS}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote fig_trajectories_{DS}.png/pdf  (n={len(full)} FULL_SPAN cells)")


if __name__ == "__main__":
    main()
