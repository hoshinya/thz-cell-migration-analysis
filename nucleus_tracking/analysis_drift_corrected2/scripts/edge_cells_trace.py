"""
Edge-cell tracing: restrict to the cells that sit AT the wound edge at t = 0
and trace their movement over the whole experiment.

Differs from leading_edge_timecourse.py (which takes the closest 10% of all
frame-0 cells) by using an ABSOLUTE distance criterion: a FULL_SPAN, event-free
track is an "edge cell" if its frame-0 centroid lies within EDGE_DIST_UM of the
frame-0 wound region (signed distance <= EDGE_DIST_UM; cells protruding INTO
the wound have negative distance and are always included).

Wound definition matches the analysis proper (NUCLEUS_CFG): 60x60-px block
grid on the frame-0 mask, blocks with < 5 % cell coverage = wound; the signed
Euclidean distance map is  sd = EDT(outside wound) - EDT(inside wound).

Per dataset (results/<ds>/analysis/):
  edge_per_cell_metrics.csv     - per edge cell: speed, net disp, linearity,
                                  start/end signed wound distance, advance_um
  edge_speed_timecourse.csv     - per-step mean/SEM/median/IQR over edge cells
  plots/edge_trajectories.png   - trajectory overlay (frame 0 + last frame)
  plots/edge_speed_timecourse.png
Comparison (results/comparison/):
  edge_summary.csv, edge_speed_compare.png, edge_advance_compare.png

Usage:  python edge_cells_trace.py [--edge-um 66] [DATASET ...]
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
import run_all as RA  # noqa: E402  (NUCLEUS_CFG)

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected2")
DATA = ROOT / "Data"
RESULTS = ROOT / "results"

CFG = RA.NUCLEUS_CFG
PX_UM = CFG.px_um                       # 1.1
BLOCK = CFG.block_px                    # 60
WOUND_THR = CFG.wound_block_threshold   # 0.05
EDGE_DIST_UM_DEFAULT = 66.0             # one wound block = ~3 nuclear radii
NET_CMAP_MAX_UM = 150.0

# 0.8-mm analysis ROI (explicitly re-checked here even though v2 tracks are
# already built on ROI-filtered detections)
CX, CY = 960.0, 540.0
ROI_PX = 0.8 * 1000.0 / PX_UM           # 727.3 px


def detect_dt_hr(ds_dir: Path) -> float:
    wm = ds_dir / "analysis" / "wound_metrics.csv"
    if wm.exists():
        with open(wm) as f:
            next(f); next(f)
            return float(next(f).split(",")[1])
    return CFG.dt_min / 60.0


def load_tracks_and_meta(ds_dir: Path):
    tracks = defaultdict(list)
    with open(ds_dir / "tracks" / "tracks.csv") as f:
        next(f)
        for line in f:
            tid, fr, _, y, x, _ = line.strip().split(",")
            tracks[int(tid)].append((int(fr), float(y), float(x)))
    for tid in tracks:
        tracks[tid].sort()
    meta = {}
    with open(ds_dir / "tracks" / "tracks_meta.csv") as f:
        for r in csv.DictReader(f):
            meta[int(r["track_id"])] = r
    return tracks, meta


def signed_wound_distance(mask0: np.ndarray):
    """Signed distance [px] to the frame-0 wound region: positive outside,
    negative inside, 0 on the boundary. Returns (sd, wound_pix)."""
    H, W = mask0.shape
    binmask = (mask0 > 0).astype(np.float32)
    cs = np.pad(np.cumsum(np.cumsum(binmask, 0), 1), ((1, 0), (1, 0)))
    nyb, nxb = H // BLOCK, W // BLOCK
    wound_pix = np.zeros((H, W), dtype=bool)
    for iy in range(nyb):
        for ix in range(nxb):
            y0, y1 = iy * BLOCK, (iy + 1) * BLOCK
            x0, x1 = ix * BLOCK, (ix + 1) * BLOCK
            cov = (cs[y1, x1] - cs[y0, x1] - cs[y1, x0] + cs[y0, x0]) / (BLOCK * BLOCK)
            if cov < WOUND_THR:
                wound_pix[y0:y1, x0:x1] = True
    if not wound_pix.any():
        return None, wound_pix
    sd = ndi.distance_transform_edt(~wound_pix) - ndi.distance_transform_edt(wound_pix)
    return sd, wound_pix


def interp_track(seq, n_frames):
    frames = np.array([r[0] for r in seq])
    ys = np.array([r[1] for r in seq]); xs = np.array([r[2] for r in seq])
    full = np.arange(0, n_frames)
    if len(full) != len(frames):
        ys = np.interp(full, frames, ys)
        xs = np.interp(full, frames, xs)
    return ys, xs


def sd_at(sd, y, x):
    yy = min(max(int(round(y)), 0), sd.shape[0] - 1)
    xx = min(max(int(round(x)), 0), sd.shape[1] - 1)
    return float(sd[yy, xx])


def process(name: str, edge_um: float):
    ds_dir = RESULTS / name
    ana_dir = ds_dir / "analysis"
    if not (ds_dir / "tracks" / "tracks.csv").exists():
        print(f"[{name}] skip — no tracks"); return None

    tracks, meta = load_tracks_and_meta(ds_dir)
    with open(ds_dir / "all_frames" / "centroids.csv") as f:
        next(f)
        n_frames = max(int(line.split(",")[0]) for line in f) + 1
    last_frame = n_frames - 1
    DT_HR = detect_dt_hr(ds_dir)

    # event-free tracks spanning the whole experiment (division/fusion excluded
    # via the has_event flag from the geometric endpoint tests)
    full_span = [tid for tid, m in meta.items()
                 if int(m["first_frame"]) == 0 and int(m["last_frame"]) == last_frame
                 and m["has_event"] == "False"]
    if not full_span:
        print(f"[{name}] skip — no FULL_SPAN tracks"); return None

    # explicit strict-ROI filter: (i) frame-0 position inside the 0.8-mm circle,
    # (ii) EVERY position (incl. gap-interpolated) inside it — a cell that ever
    # leaves the ROI during the trace is excluded.
    strict = []
    n_out_start = n_exit = 0
    for tid in full_span:
        ys, xs = interp_track(tracks[tid], n_frames)
        rr = np.hypot(xs - CX, ys - CY)
        if rr[0] > ROI_PX:
            n_out_start += 1; continue
        if rr.max() > ROI_PX:
            n_exit += 1; continue
        strict.append(tid)
    print(f"[{name}] FULL_SPAN(event-free)={len(full_span)}  "
          f"excluded: start-outside-ROI={n_out_start}, exits-ROI={n_exit}  "
          f"-> strict-ROI n={len(strict)}")

    mask0 = np.load(ds_dir / "all_frames" / "masks" / "mask_00.npy")
    sd, wound_pix = signed_wound_distance(mask0)
    if sd is None:
        print(f"[{name}] skip — no wound at frame 0"); return None

    edge_px = edge_um / PX_UM
    edge = []
    for tid in strict:
        y0 = float(meta[tid]["first_y"]); x0 = float(meta[tid]["first_x"])
        if sd_at(sd, y0, x0) <= edge_px:
            edge.append(tid)
    nonedge = [tid for tid in strict if tid not in set(edge)]
    print(f"[{name}] edge(<= {edge_um:g} um)={len(edge)}, non-edge={len(nonedge)}, "
          f"dt={DT_HR*60:.0f} min")
    if len(edge) < 3:
        print(f"[{name}] skip — too few edge cells"); return None

    # ---- per-cell metrics ----
    rows = []
    speed_mat = np.full((len(edge), n_frames - 1), np.nan)
    for i, tid in enumerate(edge):
        ys, xs = interp_track(tracks[tid], n_frames)
        steps_um = np.hypot(np.diff(ys), np.diff(xs)) * PX_UM
        speed_mat[i] = steps_um / DT_HR
        L = float(steps_um.sum())
        net = float(np.hypot(ys[-1] - ys[0], xs[-1] - xs[0]) * PX_UM)
        dur = last_frame * DT_HR
        sd0 = sd_at(sd, ys[0], xs[0]) * PX_UM
        sd1 = sd_at(sd, ys[-1], xs[-1]) * PX_UM
        rows.append({"track_id": tid,
                     "start_x_um": xs[0] * PX_UM, "start_y_um": ys[0] * PX_UM,
                     "end_x_um": xs[-1] * PX_UM, "end_y_um": ys[-1] * PX_UM,
                     "path_len_um": L, "net_disp_um": net,
                     "duration_hr": dur,
                     "mean_speed_umh": L / dur, "net_speed_umh": net / dur,
                     "linearity": net / L if L > 0 else 0.0,
                     "start_wound_dist_um": sd0, "end_wound_dist_um": sd1,
                     "advance_um": sd0 - sd1})
    with open(ana_dir / "edge_per_cell_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v)
                        for k, v in r.items()})

    # ---- speed timecourse ----
    n_t = (~np.isnan(speed_mat)).sum(0)
    mean_t = np.nanmean(speed_mat, 0)
    sem_t = np.nanstd(speed_mat, 0, ddof=1) / np.sqrt(np.maximum(n_t, 1))
    med_t = np.nanmedian(speed_mat, 0)
    p25_t = np.nanpercentile(speed_mat, 25, 0)
    p75_t = np.nanpercentile(speed_mat, 75, 0)
    times = np.arange(n_frames - 1) * DT_HR + DT_HR / 2
    with open(ana_dir / "edge_speed_timecourse.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_start_frame", "time_mid_hr", "n", "mean_umh", "sem_umh",
                    "median_umh", "p25_umh", "p75_umh"])
        for t in range(n_frames - 1):
            w.writerow([t, f"{times[t]:.3f}", int(n_t[t]), f"{mean_t[t]:.3f}",
                        f"{sem_t[t]:.3f}", f"{med_t[t]:.3f}",
                        f"{p25_t[t]:.3f}", f"{p75_t[t]:.3f}"])

    # ---- trajectory overlay ----
    plots = ana_dir / "plots"; plots.mkdir(exist_ok=True)
    files = sorted([p for p in (DATA / name).iterdir()
                    if p.suffix.lower() == ".bmp"])
    raw0 = np.asarray(Image.open(files[0]).convert("L"))
    rawL = np.asarray(Image.open(files[-1]).convert("L"))
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    for ax, raw, ttl in zip(
            axes, [raw0, rawL],
            [f"{name}  frame 0  (start positions ■, wound edge cells)",
             f"{name}  frame {last_frame}  (end positions ●)"]):
        ax.imshow(raw, cmap="gray", alpha=0.55)
        ax.set_title(ttl, fontsize=12)
        ax.set_xlim(0, raw.shape[1]); ax.set_ylim(raw.shape[0], 0)
        ax.set_xticks([]); ax.set_yticks([])
    from matplotlib.patches import Circle
    # 0.8-mm ROI for context
    for ax in axes:
        ax.add_patch(Circle((CX, CY), ROI_PX, fill=False, ec="red",
                            lw=1.8, ls="--", alpha=0.9))
    cmap = plt.cm.plasma
    for r, tid in zip(rows, edge):
        ys, xs = interp_track(tracks[tid], n_frames)
        col = cmap(min(r["net_disp_um"] / NET_CMAP_MAX_UM, 1.0))
        for ax in axes:
            ax.plot(xs, ys, "-", lw=1.0, color=col, alpha=0.85)
        axes[0].plot(xs[0], ys[0], "s", ms=4, color=col, mec="white", mew=0.5)
        axes[1].plot(xs[-1], ys[-1], "o", ms=4, color=col, mec="white", mew=0.5)
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, NET_CMAP_MAX_UM), cmap=cmap)
    fig.colorbar(sm, ax=axes, label="net displacement [μm]", fraction=0.025,
                 location="right", shrink=0.7)
    fig.suptitle(f"{name} — wound-edge cells at t=0 (dist ≤ {edge_um:g} µm, "
                 f"strict 0.8-mm ROI, FULL_SPAN event-free, n={len(edge)})",
                 fontsize=13)
    fig.savefig(plots / "edge_trajectories.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- combined figure: ALL strict-ROI cells (edge + non-edge) ----
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    for ax, raw, ttl in zip(
            axes, [raw0, rawL],
            [f"{name}  frame 0  (start positions)",
             f"{name}  frame {last_frame}  (end positions)"]):
        ax.imshow(raw, cmap="gray", alpha=0.55)
        ax.set_title(ttl, fontsize=12)
        ax.set_xlim(0, raw.shape[1]); ax.set_ylim(raw.shape[0], 0)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes:
        ax.add_patch(Circle((CX, CY), ROI_PX, fill=False, ec="red",
                            lw=1.8, ls="--", alpha=0.9))
    # non-edge cells: thin steel-blue
    for tid in nonedge:
        ys, xs = interp_track(tracks[tid], n_frames)
        for ax in axes:
            ax.plot(xs, ys, "-", lw=0.6, color="steelblue", alpha=0.45)
        axes[0].plot(xs[0], ys[0], ".", ms=3, color="steelblue", alpha=0.6)
        axes[1].plot(xs[-1], ys[-1], ".", ms=3, color="steelblue", alpha=0.6)
    # edge cells: plasma by net displacement (on top)
    for r, tid in zip(rows, edge):
        ys, xs = interp_track(tracks[tid], n_frames)
        col = cmap(min(r["net_disp_um"] / NET_CMAP_MAX_UM, 1.0))
        for ax in axes:
            ax.plot(xs, ys, "-", lw=1.0, color=col, alpha=0.9)
        axes[0].plot(xs[0], ys[0], "s", ms=4, color=col, mec="white", mew=0.5)
        axes[1].plot(xs[-1], ys[-1], "o", ms=4, color=col, mec="white", mew=0.5)
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, NET_CMAP_MAX_UM), cmap=cmap)
    fig.colorbar(sm, ax=axes, label="edge-cell net displacement [μm]",
                 fraction=0.025, location="right", shrink=0.7)
    import matplotlib.lines as mlines
    axes[0].legend(handles=[
        mlines.Line2D([], [], color="steelblue", lw=1.5,
                      label=f"non-edge in ROI (n={len(nonedge)})"),
        mlines.Line2D([], [], color=plt.cm.plasma(0.7), lw=1.5,
                      label=f"wound-edge (n={len(edge)})"),
        mlines.Line2D([], [], color="red", lw=1.5, ls="--", label="0.8-mm ROI")],
        loc="lower right", fontsize=9, framealpha=0.9)
    fig.suptitle(f"{name} — all strict-ROI FULL_SPAN cells "
                 f"(n={len(strict)}: edge {len(edge)} + non-edge {len(nonedge)})",
                 fontsize=13)
    fig.savefig(plots / "roi_all_trajectories.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- speed timecourse plot ----
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.errorbar(times, mean_t, yerr=sem_t, fmt="o-", color="darkorange", lw=1.8,
                capsize=3, label=f"mean ± SEM (n={len(edge)})")
    ax.plot(times, med_t, "s--", color="steelblue", lw=1.5, label="median", alpha=0.9)
    ax.fill_between(times, p25_t, p75_t, color="steelblue", alpha=0.15,
                    label="25–75 percentile")
    ax.set_xlabel("time [hr]"); ax.set_ylabel("speed [μm/hr]")
    ax.set_title(f"{name} — wound-edge cell speed vs time")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(plots / "edge_speed_timecourse.png", dpi=130)
    plt.close(fig)

    adv = np.array([r["advance_um"] for r in rows])
    spd = np.array([r["mean_speed_umh"] for r in rows])
    lin = np.array([r["linearity"] for r in rows])
    print(f"[{name}] edge n={len(edge)}: speed med={np.median(spd):.2f} um/hr, "
          f"advance med={np.median(adv):.1f} um, linearity med={np.median(lin):.3f}")
    return {"dataset": name, "n_edge": len(edge), "n_full_span": len(full_span),
            "n_strict_roi": len(strict), "n_nonedge": len(nonedge),
            "n_excl_start_outside": n_out_start, "n_excl_exits_roi": n_exit,
            "edge_um": edge_um,
            "speed_median_umh": float(np.median(spd)),
            "speed_mean_umh": float(spd.mean()),
            "advance_median_um": float(np.median(adv)),
            "advance_mean_um": float(adv.mean()),
            "linearity_median": float(np.median(lin)),
            "times": times.tolist(), "mean": mean_t.tolist(), "sem": sem_t.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge-um", type=float, default=EDGE_DIST_UM_DEFAULT)
    ap.add_argument("datasets", nargs="*", default=None)
    args = ap.parse_args()

    datasets = sorted([p.name for p in RESULTS.iterdir()
                       if p.is_dir() and ("WH" in p.name)
                       and (p / "tracks" / "tracks.csv").exists()])
    if args.datasets:
        datasets = [d for d in datasets if d in args.datasets]
    print(f"edge-cell tracing: dist <= {args.edge_um:g} um, datasets: {datasets}")

    summaries = []
    for ds in datasets:
        s = process(ds, args.edge_um)
        if s:
            summaries.append(s)
    if not summaries:
        return

    cmp_dir = RESULTS / "comparison"; cmp_dir.mkdir(exist_ok=True)
    cols = ["dataset", "n_edge", "n_nonedge", "n_strict_roi", "n_full_span",
            "n_excl_start_outside", "n_excl_exits_roi", "edge_um",
            "speed_median_umh", "speed_mean_umh", "advance_median_um",
            "advance_mean_um", "linearity_median"]
    with open(cmp_dir / "edge_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in summaries:
            w.writerow({k: (f"{s[k]:.3f}" if isinstance(s[k], float) else s[k])
                        for k in cols})

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab20(np.linspace(0, 1, len(summaries)))
    for s, col in zip(summaries, colors):
        ax.errorbar(s["times"], s["mean"], yerr=s["sem"], fmt="o-", ms=3,
                    lw=1.2, capsize=2, color=col,
                    label=f"{s['dataset']} (n={s['n_edge']})")
    ax.set_xlabel("time [hr]"); ax.set_ylabel("mean speed [μm/hr]")
    ax.set_title(f"Wound-edge cell speed time course (dist ≤ {summaries[0]['edge_um']:g} µm)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(cmp_dir / "edge_speed_compare.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    names = [s["dataset"] for s in summaries]
    ax.bar(names, [s["advance_median_um"] for s in summaries],
           color="steelblue", alpha=0.85, label="median wound-ward advance [µm]")
    ax.plot(names, [s["speed_median_umh"] for s in summaries], "o-",
            color="crimson", label="median speed [µm/hr]")
    ax.set_ylabel("advance [µm] / speed [µm/hr]")
    ax.set_title("Edge-cell wound-ward advance and speed by dataset")
    ax.grid(True, alpha=0.3, axis="y"); ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(cmp_dir / "edge_advance_compare.png", dpi=130)
    plt.close(fig)
    print(f"\nwrote comparison: edge_summary.csv, edge_speed_compare.png, "
          f"edge_advance_compare.png")


if __name__ == "__main__":
    main()
