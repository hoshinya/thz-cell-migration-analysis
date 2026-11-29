"""
Mean cell speed vs time, with 20th and 75th percentile band, for v2 (ROI 0.8mm).

Reproduces the population "mean cell speed vs time" curve (EVENT_FREE cohort,
per frame-step instantaneous speed) for every dataset, and overlays the
20th–75th percentile band requested by the user (instead of the usual 25-75).

Because v2 tracks are already restricted to cells inside the 0.8-mm ROI, this
curve describes the migration speed of all cells within 0.8 mm of the image
centre.

Outputs (per dataset, results/<ds>/analysis/):
  speed_timecourse_{TAG}.png   - mean line + 20-75 percentile band (+median)
  speed_timecourse_{TAG}.csv   - t, n, mean, sem, p20, p50, p75
Comparison (results/comparison/):
  speed_timecourse_{TAG}_grid.png  - all datasets in a grid
"""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected2")
RESULTS = ROOT / "results"

PX_UM = 1.1
DT_HR = 20.0 / 60.0
P_LOW, P_HIGH = 25, 75   # requested percentiles
TAG = f"p{P_LOW}p{P_HIGH}"


def load_tracks_meta(ds_dir: Path):
    tracks = defaultdict(list)
    with open(ds_dir / "tracks" / "tracks.csv") as f:
        next(f)
        for line in f:
            tid, fr, _lbl, y, x, _a = line.strip().split(",")
            tracks[int(tid)].append((int(fr), float(y), float(x)))
    for tid in tracks:
        tracks[tid].sort(key=lambda r: r[0])
    has_event = {}
    with open(ds_dir / "tracks" / "tracks_meta.csv") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            has_event[int(row["track_id"])] = (row["has_event"] == "True")
    return tracks, has_event


def step_speeds_by_frame(tracks, has_event, n_frames):
    """EVENT_FREE per-step speeds keyed by start frame (mirrors pipeline)."""
    per_t = defaultdict(list)
    for tid, seq in tracks.items():
        if has_event.get(tid, False):
            continue
        for k in range(1, len(seq)):
            f0, y0, x0 = seq[k - 1]
            f1, y1, x1 = seq[k]
            gap = f1 - f0
            v = np.hypot(y1 - y0, x1 - x0) * PX_UM / (gap * DT_HR)
            per_t[f0].append(v)
    return per_t


def compute(ds: str):
    ds_dir = RESULTS / ds
    tracks, has_event = load_tracks_meta(ds_dir)
    n_frames = max(fr for seq in tracks.values() for fr, _, _ in seq) + 1
    per_t = step_speeds_by_frame(tracks, has_event, n_frames)

    t = np.arange(n_frames - 1) * DT_HR
    n = np.zeros(n_frames - 1, dtype=int)
    mean = np.full(n_frames - 1, np.nan)
    sem = np.full(n_frames - 1, np.nan)
    p20 = np.full(n_frames - 1, np.nan)
    p50 = np.full(n_frames - 1, np.nan)
    p75 = np.full(n_frames - 1, np.nan)
    for i in range(n_frames - 1):
        v = np.array(per_t.get(i, []))
        n[i] = len(v)
        if len(v) >= 2:
            mean[i] = v.mean()
            sem[i] = v.std(ddof=1) / np.sqrt(len(v))
            p20[i] = np.percentile(v, P_LOW)
            p50[i] = np.percentile(v, 50)
            p75[i] = np.percentile(v, P_HIGH)
    return t, n, mean, sem, p20, p50, p75


def plot_one(ds, t, n, mean, sem, p20, p50, p75, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(1, 1, figsize=(11, 5.5))
    ax.fill_between(t, p20, p75, color="steelblue", alpha=0.20,
                    label=f"{P_LOW}–{P_HIGH} percentile")
    ax.plot(t, p50, "--", color="steelblue", lw=1.3, alpha=0.9, label="median")
    ax.plot(t, mean, "-o", color="darkorange", ms=3.5, lw=1.8,
            label="mean ± SEM")
    ax.fill_between(t, mean - sem, mean + sem, color="darkorange", alpha=0.35,
                    linewidth=0)
    ax.set_xlabel("time [hr]")
    ax.set_ylabel("cell speed [μm/hr]")
    ax.set_title(f"{ds} — mean cell speed vs time (ROI 0.8mm, "
                 f"{P_LOW}–{P_HIGH} pct band)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    if own:
        fig.tight_layout()
        out = RESULTS / ds / "analysis" / f"speed_timecourse_{TAG}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        return out


def main():
    datasets = sorted([p.name for p in RESULTS.iterdir()
                       if p.is_dir() and ("WH" in p.name)
                       and (p / "tracks" / "tracks.csv").exists()])
    print(f"v2 ROI datasets: {datasets}")

    results = {}
    for ds in datasets:
        t, n, mean, sem, p20, p50, p75 = compute(ds)
        results[ds] = (t, n, mean, sem, p20, p50, p75)
        # per-dataset figure
        out = plot_one(ds, t, n, mean, sem, p20, p50, p75)
        # per-dataset csv
        csvp = RESULTS / ds / "analysis" / f"speed_timecourse_{TAG}.csv"
        with open(csvp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_start_frame", "time_hr", "n", "mean_umh", "sem_umh",
                        f"p{P_LOW}_umh", "median_umh", f"p{P_HIGH}_umh"])
            for i in range(len(t)):
                w.writerow([i, f"{t[i]:.3f}", int(n[i]),
                            f"{mean[i]:.3f}" if not np.isnan(mean[i]) else "",
                            f"{sem[i]:.3f}" if not np.isnan(sem[i]) else "",
                            f"{p20[i]:.3f}" if not np.isnan(p20[i]) else "",
                            f"{p50[i]:.3f}" if not np.isnan(p50[i]) else "",
                            f"{p75[i]:.3f}" if not np.isnan(p75[i]) else ""])
        gm = np.nansum(mean * n) / n.sum()
        print(f"  {ds}: grand mean {gm:.2f} um/hr, "
              f"median p20-p75 span {np.nanmedian(p75-p20):.2f}")

    # combined grid
    ncol = 2
    nrow = (len(datasets) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.2 * nrow), squeeze=False)
    for k, ds in enumerate(datasets):
        ax = axes[k // ncol, k % ncol]
        plot_one(ds, *results[ds], ax=ax)
    for j in range(len(datasets), nrow * ncol):
        axes[j // ncol, j % ncol].axis("off")
    fig.suptitle(f"ROI 0.8mm — mean cell speed vs time with {P_LOW}-{P_HIGH} percentile band",
                 fontsize=14, y=1.0)
    fig.tight_layout()
    grid = RESULTS / "comparison" / f"speed_timecourse_{TAG}_grid.png"
    fig.savefig(grid, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {grid}")


if __name__ == "__main__":
    main()
