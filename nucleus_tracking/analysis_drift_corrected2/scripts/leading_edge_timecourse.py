"""
FULL_SPAN cell speed time-course analysis.

Two modes:
  default          : restrict to FULL_SPAN tracks AND keep only the cells whose
                     frame-0 position is closest to the wound (leading edge,
                     LEADING_FRAC of all frame-0 cells).
  --all-full-span  : restrict to FULL_SPAN tracks only — leading-edge filter
                     disabled, so every cell that is trackable end-to-end is
                     averaged together.

Protocol (per dataset):
  1. Restrict to FULL_SPAN tracks (event-free, present from frame 0 to last frame)
     so the same individual cell is followed over the entire experiment.
  2. (default only) At frame 0, find the wound mask (block-density <
     WOUND_BLOCK_THR) and compute the per-pixel distance to the nearest wound
     pixel.  Select the closest LEADING_FRAC of all frame-0 cells.
  3. For each selected cell, compute step-by-step speed (μm/hr) at every
     frame transition.
  4. Aggregate across selected cells per time step (mean, SEM, median, IQR).
  5. Output trajectory overlays (frame 0 and last frame) and the time course
     plot.

Outputs (per dataset, under results/<dataset>/analysis/):
  <prefix>_speed_timecourse.csv
  plots/<prefix>_trajectories.png
  plots/<prefix>_speed_timecourse.png
where <prefix> = "leading_edge" or "full_span" depending on mode.

Comparison report (under results/comparison/):
  <prefix>_speed_compare.png  -  all-dataset mean speed overlay
  <prefix>_summary.csv        -  per-dataset summary
"""
from __future__ import annotations
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pipeline import CONFIG  # noqa: E402

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected2")
DATA = ROOT / "Data"
RESULTS = ROOT / "results"

LEADING_FRAC = 0.10            # fraction of all-frame-0 cells to keep
PX_UM = CONFIG.px_um
BLOCK = CONFIG.block_px
WOUND_BLOCK_THR = CONFIG.wound_block_threshold
# 0.8-mm analysis ROI (drawn on trajectory overlays; v2 tracks are ROI-built)
ROI_CX, ROI_CY = 960.0, 540.0
ROI_PX = 0.8 * 1000.0 / PX_UM  # 727.3 px
# DT_HR is per-dataset; we read it from each dataset's wound_metrics.csv at runtime.


def detect_dt_hr(ds_dir: Path) -> float:
    """Read the frame interval (hours) from the dataset's wound_metrics.csv.
    Row 0 has time=0; row 1 has time = DT_HR.  Fallback to CONFIG default."""
    wm = ds_dir / "analysis" / "wound_metrics.csv"
    if wm.exists():
        with open(wm) as f:
            next(f)  # header
            next(f)  # frame 0, time=0
            r1 = next(f).strip().split(",")
            return float(r1[1])
    return CONFIG.dt_min / 60.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def load_tracks_and_meta(ds_dir: Path):
    tracks = defaultdict(list)
    with open(ds_dir / "tracks" / "tracks.csv") as f:
        next(f)
        for line in f:
            tid, fr, _, y, x, a = line.strip().split(",")
            tracks[int(tid)].append((int(fr), float(y), float(x), int(a)))
    for tid in tracks:
        tracks[tid].sort(key=lambda r: r[0])

    meta = {}
    with open(ds_dir / "tracks" / "tracks_meta.csv") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            tid = int(row["track_id"])
            meta[tid] = {
                "first_frame": int(row["first_frame"]),
                "last_frame": int(row["last_frame"]),
                "first_y": float(row["first_y"]),
                "first_x": float(row["first_x"]),
                "present_at_last": row["present_at_last"] == "True",
                "has_event": row["has_event"] == "True",
            }
    return tracks, meta


def wound_distance_map(mask0: np.ndarray) -> np.ndarray:
    """For frame 0's cell mask, return a pixel-level distance map where each
    pixel value is the Euclidean distance (in pixels) to the nearest wound
    block.  Pixels INSIDE wound blocks have distance 0."""
    H, W = mask0.shape
    binmask = (mask0 > 0).astype(np.float32)
    cs = np.cumsum(np.cumsum(binmask, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    nyb = H // BLOCK; nxb = W // BLOCK
    dens = np.zeros((nyb, nxb), dtype=np.float32)
    for iy in range(nyb):
        for ix in range(nxb):
            y0, y1 = iy * BLOCK, (iy + 1) * BLOCK
            x0, x1 = ix * BLOCK, (ix + 1) * BLOCK
            dens[iy, ix] = (cs[y1, x1] - cs[y0, x1] - cs[y1, x0] + cs[y0, x0]) / (BLOCK * BLOCK)
    wound_blocks = dens < WOUND_BLOCK_THR
    # upsample block mask to pixel resolution
    wound_pix = np.zeros((H, W), dtype=bool)
    for iy in range(nyb):
        for ix in range(nxb):
            if wound_blocks[iy, ix]:
                wound_pix[iy * BLOCK:(iy + 1) * BLOCK,
                          ix * BLOCK:(ix + 1) * BLOCK] = True
    # distance from non-wound pixels to nearest wound pixel
    return ndi.distance_transform_edt(~wound_pix)


def count_total_cells_frame0(ds_dir: Path) -> int:
    cnt = 0
    with open(ds_dir / "all_frames" / "centroids.csv") as f:
        next(f)
        for line in f:
            if int(line.split(",", 1)[0]) == 0:
                cnt += 1
    return cnt


def process_dataset(name: str, *, leading_filter: bool, prefix: str,
                    title_label: str) -> dict | None:
    ds_dir = RESULTS / name
    ana_dir = ds_dir / "analysis"
    if not (ds_dir / "tracks" / "tracks.csv").exists():
        print(f"[{name}] skipping — no tracks")
        return None

    tracks, meta = load_tracks_and_meta(ds_dir)
    # last frame from centroids
    with open(ds_dir / "all_frames" / "centroids.csv") as f:
        next(f)
        n_frames = max(int(line.split(",")[0]) for line in f) + 1
    last_frame = n_frames - 1
    DT_HR = detect_dt_hr(ds_dir)
    print(f"[{name}] DT_HR detected: {DT_HR:.4f} hr ({DT_HR*60:.1f} min)")

    # FULL_SPAN event-free cohort
    full_span = [tid for tid, m in meta.items()
                 if m["first_frame"] == 0 and m["last_frame"] == last_frame
                 and not m["has_event"]]
    if not full_span:
        print(f"[{name}] no FULL_SPAN tracks — skipping")
        return None

    total_cells_frame0 = count_total_cells_frame0(ds_dir)

    if leading_filter:
        # wound distance map at frame 0
        mask0 = np.load(ds_dir / "all_frames" / "masks" / "mask_00.npy")
        dist_map = wound_distance_map(mask0)
        ranked = []
        for tid in full_span:
            y0, x0 = meta[tid]["first_y"], meta[tid]["first_x"]
            d = float(dist_map[int(round(y0)), int(round(x0))])
            ranked.append((d, tid))
        ranked.sort()  # closest first
        n_target = max(5, int(round(LEADING_FRAC * total_cells_frame0)))
        n_sel = min(n_target, len(full_span))
        selected = [tid for _, tid in ranked[:n_sel]]
        print(f"[{name}] FULL_SPAN={len(full_span)}, total_frame0={total_cells_frame0}, "
              f"target={n_target}, selected={n_sel}")
    else:
        selected = list(full_span)
        n_sel = len(selected)
        print(f"[{name}] FULL_SPAN={len(full_span)}, total_frame0={total_cells_frame0}, "
              f"selected ALL FULL_SPAN = {n_sel}")

    # per-cell speed table: rows are tracks, cols are frame transitions
    speed_mat = np.full((n_sel, n_frames - 1), np.nan, dtype=np.float64)
    for i, tid in enumerate(selected):
        seq = tracks[tid]
        # interpolate single-frame gaps so we have one entry per frame
        frames = np.array([r[0] for r in seq])
        ys = np.array([r[1] for r in seq])
        xs = np.array([r[2] for r in seq])
        full = np.arange(0, n_frames)
        if len(full) != len(frames):
            ys = np.interp(full, frames, ys)
            xs = np.interp(full, frames, xs)
            frames = full
        # step displacements (μm) / DT_HR
        dys = np.diff(ys); dxs = np.diff(xs)
        speed_mat[i] = np.hypot(dys, dxs) * PX_UM / DT_HR

    # per-time stats
    n_per_t = (~np.isnan(speed_mat)).sum(axis=0)
    mean_t = np.nanmean(speed_mat, axis=0)
    std_t = np.nanstd(speed_mat, axis=0, ddof=1)
    sem_t = std_t / np.sqrt(np.maximum(n_per_t, 1))
    median_t = np.nanmedian(speed_mat, axis=0)
    p25_t = np.nanpercentile(speed_mat, 25, axis=0)
    p75_t = np.nanpercentile(speed_mat, 75, axis=0)
    times = np.arange(n_frames - 1) * DT_HR + DT_HR / 2  # mid-step

    # save CSV
    out_csv = ana_dir / f"{prefix}_speed_timecourse.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_start_frame", "time_mid_hr", "n",
                    "mean_umh", "sem_umh", "median_umh", "p25_umh", "p75_umh"])
        for t in range(n_frames - 1):
            w.writerow([t, f"{times[t]:.3f}", int(n_per_t[t]),
                        f"{mean_t[t]:.3f}", f"{sem_t[t]:.3f}",
                        f"{median_t[t]:.3f}",
                        f"{p25_t[t]:.3f}", f"{p75_t[t]:.3f}"])
    print(f"[{name}] wrote {out_csv.name}")

    # ----- plots -----
    plots_dir = ana_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1) trajectory overlay (frame 0 + last frame)
    files = sorted([p for p in (DATA / name).iterdir()
                    if p.suffix.lower() == ".bmp"])
    raw0 = np.asarray(Image.open(files[0]).convert("L"))
    raw_last = np.asarray(Image.open(files[-1]).convert("L"))

    from matplotlib.patches import Circle
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    for ax, raw, ttl in zip(axes,
                              [raw0, raw_last],
                              [f"{name}  frame 0  (start positions ■)",
                               f"{name}  frame {last_frame}  (end positions ●)"]):
        ax.imshow(raw, cmap="gray", alpha=0.55)
        ax.add_patch(Circle((ROI_CX, ROI_CY), ROI_PX, fill=False, ec="red",
                            lw=1.8, ls="--", alpha=0.9))
        ax.set_title(ttl, fontsize=12)
        ax.set_xlim(0, raw.shape[1]); ax.set_ylim(raw.shape[0], 0)
        ax.set_xticks([]); ax.set_yticks([])

    # color each track by its net displacement magnitude
    cmap = plt.cm.plasma
    for tid in selected:
        seq = tracks[tid]
        ys = np.array([r[1] for r in seq])
        xs = np.array([r[2] for r in seq])
        if len(ys) < 2:
            continue
        net = np.hypot(ys[-1] - ys[0], xs[-1] - xs[0]) * PX_UM
        col = cmap(min(net / 150.0, 1.0))   # 0-150 μm
        # draw trajectory on BOTH frames
        for ax in axes:
            ax.plot(xs, ys, "-", lw=1.0, color=col, alpha=0.85)
        # start marker (square) on frame 0
        axes[0].plot(xs[0], ys[0], "s", ms=4, color=col,
                      mec="white", mew=0.5)
        # end marker (circle) on last frame
        axes[1].plot(xs[-1], ys[-1], "o", ms=4, color=col,
                      mec="white", mew=0.5)
    # colorbar
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin=0, vmax=150), cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=axes, label="net displacement [μm]", fraction=0.025,
                 location="right", shrink=0.7)
    fig.suptitle(f"{name}  — {title_label}  (n={n_sel})", fontsize=13)
    out_png = plots_dir / f"{prefix}_trajectories.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[{name}] wrote {out_png.name}")

    # 2) speed time course plot
    fig, ax = plt.subplots(1, 1, figsize=(11, 5.5))
    ax.errorbar(times, mean_t, yerr=sem_t, fmt="o-", color="darkorange",
                 lw=1.8, capsize=3, label=f"mean ± SEM  (n={n_sel})")
    ax.plot(times, median_t, "s--", color="steelblue", lw=1.5,
             label="median", alpha=0.9)
    ax.fill_between(times, p25_t, p75_t, color="steelblue", alpha=0.15,
                     label="25–75 percentile")
    ax.set_xlabel("time [hr]"); ax.set_ylabel("speed [μm/hr]")
    ax.set_title(f"{name}  — {title_label} cell speed vs time")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    out_png = plots_dir / f"{prefix}_speed_timecourse.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"[{name}] wrote {out_png.name}")

    return {"dataset": name, "n_selected": int(n_sel),
            "n_full_span": len(full_span),
            "n_total_frame0": int(total_cells_frame0),
            "times_hr": times.tolist(),
            "mean_umh": mean_t.tolist(),
            "sem_umh": sem_t.tolist(),
            "median_umh": median_t.tolist(),
            "p25_umh": p25_t.tolist(),
            "p75_umh": p75_t.tolist()}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-full-span", action="store_true",
                    help="disable the leading-edge 10%% filter and average over "
                         "every FULL_SPAN track")
    args = ap.parse_args()

    leading_filter = not args.all_full_span
    prefix = "leading_edge" if leading_filter else "full_span"
    title_label = ("leading-edge cells (closest "
                   f"{LEADING_FRAC*100:.0f}% of frame-0 cells, FULL_SPAN)"
                   if leading_filter else
                   "all FULL_SPAN cells")

    datasets = sorted([p.name for p in RESULTS.iterdir()
                       if p.is_dir() and (p / "tracks" / "tracks.csv").exists()])
    print(f"mode: {prefix}")
    print(f"datasets: {datasets}")

    summaries = []
    for name in datasets:
        s = process_dataset(name, leading_filter=leading_filter,
                             prefix=prefix, title_label=title_label)
        if s:
            summaries.append(s)

    if not summaries:
        print("no datasets processed — bail")
        return

    cmp_dir = RESULTS / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)

    # comparison plot: mean ± SEM overlay
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(summaries)))
    for s, col in zip(summaries, colors):
        t = np.array(s["times_hr"])
        m = np.array(s["mean_umh"])
        e = np.array(s["sem_umh"])
        ax.errorbar(t, m, yerr=e, fmt="o-", color=col, lw=1.5,
                     capsize=2,
                     label=f"{s['dataset']}  (n={s['n_selected']})")
    ax.set_xlabel("time [hr]"); ax.set_ylabel("mean speed [μm/hr]")
    plot_title = ("Leading-edge cell speed time course (all datasets)"
                  if leading_filter
                  else "FULL_SPAN cell speed time course (all datasets)")
    ax.set_title(plot_title)
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(cmp_dir / f"{prefix}_speed_compare.png", dpi=130)
    plt.close(fig)
    print(f"wrote {prefix}_speed_compare.png")

    # summary CSV
    with open(cmp_dir / f"{prefix}_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "n_selected", "n_full_span", "n_total_frame0",
                    "mean_speed_overall_umh", "median_speed_overall_umh"])
        for s in summaries:
            arr = np.array(s["mean_umh"])
            w.writerow([s["dataset"], s["n_selected"], s["n_full_span"],
                        s["n_total_frame0"],
                        round(float(np.nanmean(arr)), 3),
                        round(float(np.nanmedian(arr)), 3)])
    print(f"wrote {prefix}_summary.csv")


if __name__ == "__main__":
    main()
