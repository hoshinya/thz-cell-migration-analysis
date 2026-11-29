"""
Per-panel, high-resolution Methods figures for several datasets.

For each dataset in DATASETS, writes panels (a)-(f) as SEPARATE files
(PNG @ 600 dpi + vector PDF) under figures/panels/<dataset>/:

  panel_a_raw.{png,pdf}          - raw nuclei (crop)
  panel_b_clahe.{png,pdf}        - CLAHE-enhanced crop
  panel_c_outlines.{png,pdf}     - Cellpose-SAM instance outlines (same crop)
  panel_d_centroids_roi.{png,pdf}- frame-0 centroids + 0.8-mm ROI
  panel_e_drift.{png,pdf}        - cumulative stage drift
  panel_f_trajectories.{png,pdf} - FULL_SPAN single-nucleus trajectories

NOTE: no (a)-(f) letters are drawn inside the panels (added later in layout).
All in-figure text is enlarged (two steps) and rendered with a drop shadow.

Sources: v1 masks/centroids (a-d), v2 drift_log (e), v2 ROI tracks (f).
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace")
V1 = ROOT / "analysis_drift_corrected"
V2 = ROOT / "analysis_drift_corrected2"
OUTBASE = ROOT / "figures" / "panels"

DATASETS = ["20260526WH", "20260527WH", "20260528WH", "20260602WH"]

PX_UM = 1.1
DT_MIN = 20.0
IMG_W, IMG_H = 1920, 1080
CX, CY = IMG_W / 2.0, IMG_H / 2.0
ROI_PX = 0.8 * 1000.0 / PX_UM      # 727.3 px
DPI = 600
CROP = 320                          # crop side in px for (a)-(c)

# fonts enlarged two steps from the previous version (≈ +4 pt)
FS_LABEL = 15      # axis labels
FS_TICK = 13       # tick labels
FS_ANNOT = 14      # in-figure annotations / scale bar
FS_LEGEND = 13     # legend text

plt.rcParams.update({
    "font.size": FS_TICK, "axes.labelsize": FS_LABEL,
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_LEGEND,
    "font.family": "DejaVu Sans", "svg.fonttype": "none",
    "axes.linewidth": 0.9, "savefig.bbox": "tight",
})

# drop shadow for text (works for both light text on images and dark text on plots)
SHADOW = [pe.withSimplePatchShadow(offset=(1.8, -1.8),
                                   shadow_rgbFace="black", alpha=0.55)]


def shadow_text(ax, *args, **kw):
    kw.setdefault("path_effects", SHADOW)
    return ax.text(*args, **kw)


def style_axes_text(ax):
    """Enlarge + shadow axis labels, tick labels and legend text."""
    for t in (ax.xaxis.label, ax.yaxis.label, ax.title):
        t.set_path_effects(SHADOW)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_path_effects(SHADOW)
    leg = ax.get_legend()
    if leg:
        for t in leg.get_texts():
            t.set_path_effects(SHADOW)


def style_colorbar(cb):
    cb.ax.yaxis.label.set_path_effects(SHADOW)
    for lbl in cb.ax.get_yticklabels():
        lbl.set_fontsize(FS_TICK); lbl.set_path_effects(SHADOW)


def outline_from_mask(mask):
    m = mask
    b = np.zeros_like(m, dtype=bool)
    b[:-1, :] |= m[:-1, :] != m[1:, :]
    b[1:, :] |= m[:-1, :] != m[1:, :]
    b[:, :-1] |= m[:, :-1] != m[:, 1:]
    b[:, 1:] |= m[:, :-1] != m[:, 1:]
    b &= m > 0
    return b


def load_meta(ds):
    meta = {}
    with open(V2 / "results" / ds / "tracks" / "tracks_meta.csv") as f:
        for r in csv.DictReader(f):
            meta[int(r["track_id"])] = r
    return meta


def load_tracks(ds):
    tr = {}
    with open(V2 / "results" / ds / "tracks" / "tracks.csv") as f:
        next(f)
        for line in f:
            tid, fr, _, y, x, _ = line.strip().split(",")
            tr.setdefault(int(tid), []).append((int(fr), float(y), float(x)))
    for tid in tr:
        tr[tid].sort()
    return tr


def frame0_centroids(ds):
    cxs, cys = [], []
    with open(V1 / "results" / ds / "all_frames" / "centroids.csv") as f:
        next(f)
        for line in f:
            fr, _, y, x, _ = line.split(",")
            if int(fr) == 0:
                cys.append(float(y)); cxs.append(float(x))
    return np.array(cxs), np.array(cys)


def scalebar(ax, length_um, cw_px, ch_px, color="white"):
    L = length_um / PX_UM
    x1 = cw_px * 0.06; y1 = ch_px * 0.93
    line, = ax.plot([x1, x1 + L], [y1, y1], color=color, lw=5,
                    solid_capstyle="butt")
    line.set_path_effects([pe.SimpleLineShadow(offset=(1.8, -1.8), alpha=0.55),
                           pe.Normal()])
    shadow_text(ax, x1 + L / 2, y1 - ch_px * 0.03, f"{length_um:g} µm",
                color=color, ha="center", va="bottom",
                fontsize=FS_ANNOT, fontweight="bold")


def save(fig, out_dir: Path, name: str):
    fig.savefig(out_dir / f"{name}.png", dpi=DPI)
    fig.savefig(out_dir / f"{name}.pdf")
    plt.close(fig)


def make_for(ds: str):
    out_dir = OUTBASE / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[{ds}] -> {out_dir}")

    raw_files = sorted((V1 / "Data" / ds).glob("*.bmp"))
    raw = np.asarray(Image.open(raw_files[0]).convert("L"))
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    enh = clahe.apply(raw)
    mask0 = np.load(V1 / "results" / ds / "all_frames" / "masks" / "mask_00.npy")
    n_cells_frame0 = int(mask0.max())

    cxs, cys = frame0_centroids(ds)
    inside = (cxs - CX) ** 2 + (cys - CY) ** 2 <= ROI_PX ** 2

    # auto-pick densest crop inside ROI
    cw = ch = CROP
    best, cx0, cy0 = -1, int(CX - cw / 2), int(CY - ch / 2)
    for yy in range(0, IMG_H - ch, 80):
        for xx in range(0, IMG_W - cw, 80):
            wcx, wcy = xx + cw / 2, yy + ch / 2
            if (wcx - CX) ** 2 + (wcy - CY) ** 2 > (ROI_PX - 220) ** 2:
                continue
            cnt = int(((cxs >= xx) & (cxs < xx + cw) &
                       (cys >= yy) & (cys < yy + ch)).sum())
            if cnt > best:
                best, cx0, cy0 = cnt, xx, yy
    sl = (slice(cy0, cy0 + ch), slice(cx0, cx0 + cw))
    raw_c, enh_c, mask_c = raw[sl], enh[sl], mask0[sl]
    rlo, rhi = np.percentile(raw_c, [2, 99.5])
    vlo, vhi = np.percentile(enh_c, [2, 99.5])
    n_crop = len(np.unique(mask_c)) - 1

    IMG_FS = (3.4, 3.4)

    # (a) raw
    fig, ax = plt.subplots(figsize=IMG_FS)
    ax.imshow(raw_c, cmap="gray", vmin=rlo, vmax=rhi, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); scalebar(ax, 50, cw, ch)
    save(fig, out_dir, "panel_a_raw")

    # (b) CLAHE
    fig, ax = plt.subplots(figsize=IMG_FS)
    ax.imshow(enh_c, cmap="gray", vmin=vlo, vmax=vhi, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); scalebar(ax, 50, cw, ch)
    save(fig, out_dir, "panel_b_clahe")

    # (c) outlines
    fig, ax = plt.subplots(figsize=IMG_FS)
    disp = np.clip((enh_c.astype(np.float32) - vlo) / max(vhi - vlo, 1) * 255,
                   0, 255).astype(np.uint8)
    rgb = np.stack([disp] * 3, -1)
    rgb[outline_from_mask(mask_c)] = [255, 40, 40]
    ax.imshow(rgb, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); scalebar(ax, 50, cw, ch)
    shadow_text(ax, 0.97, 0.03, f"n = {n_crop}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=FS_ANNOT, color="white",
                fontweight="bold")
    save(fig, out_dir, "panel_c_outlines")

    # (d) centroids + ROI
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.scatter(cxs[~inside], cys[~inside], s=3, c="#b0b0b0",
               label=f"excluded ({(~inside).sum()})")
    ax.scatter(cxs[inside], cys[inside], s=3, c="#1f6fb2",
               label=f"in ROI ({inside.sum()})")
    ax.add_patch(Circle((CX, CY), ROI_PX, fill=False, ec="crimson", lw=2.0, ls="--"))
    ax.add_patch(plt.Rectangle((cx0, cy0), cw, ch, fill=False, ec="orange", lw=1.6))
    ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower right", fontsize=FS_LEGEND, markerscale=3, framealpha=0.9)
    shadow_text(ax, 0.97, 0.97, f"{n_cells_frame0} nuclei", transform=ax.transAxes,
                ha="right", va="top", fontsize=FS_ANNOT)
    style_axes_text(ax)
    save(fig, out_dir, "panel_d_centroids_roi")

    # (e) drift
    dlog = list(csv.DictReader(open(V2 / "results" / ds / "drift_log.csv")))
    fr = np.array([int(r["frame"]) for r in dlog])
    t_hr = fr * DT_MIN / 60.0
    dxc = np.array([float(r["dx_cum_px"]) for r in dlog])
    dyc = np.array([float(r["dy_cum_px"]) for r in dlog])
    mag = np.hypot(dxc, dyc)
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.plot(t_hr, dxc, "-", color="#1f6fb2", lw=1.8, label="cumulative dx")
    ax.plot(t_hr, dyc, "-", color="#d1701a", lw=1.8, label="cumulative dy")
    ax.plot(t_hr, mag, "-", color="#333", lw=2.2, label="|cumulative|")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("time [hr]"); ax.set_ylabel("stage drift [px]")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=FS_LEGEND, loc="best")
    shadow_text(ax, 0.97, 0.04,
                f"final |cum| = {mag[-1]:.2f} px ({mag[-1]*PX_UM:.2f} µm)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_ANNOT)
    style_axes_text(ax)
    save(fig, out_dir, "panel_e_drift")

    # (f) trajectories
    meta = load_meta(ds); tracks = load_tracks(ds)
    last_frame = fr.max()
    full = [tid for tid, m in meta.items()
            if int(m["first_frame"]) == 0 and int(m["last_frame"]) == last_frame
            and m["has_event"] == "False"]
    rng = np.random.default_rng(7)
    sample = list(rng.choice(full, size=min(45, len(full)), replace=False)) if full else []
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    cmap = plt.cm.viridis
    for tid in sample:
        seq = np.array([(f_, x_, y_) for f_, y_, x_ in tracks[tid]])
        f_, xs_, ys_ = seq[:, 0], seq[:, 1], seq[:, 2]
        pts = np.column_stack([xs_, ys_]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, norm=plt.Normalize(0, last_frame),
                            linewidth=1.4, alpha=0.85)
        lc.set_array(f_[:-1])
        ax.add_collection(lc)
    ax.add_patch(Circle((CX, CY), ROI_PX, fill=False, ec="crimson", lw=1.8, ls="--"))
    ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(0, last_frame * DT_MIN / 60.0))
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("time [hr]", fontsize=FS_LABEL)
    style_colorbar(cb)
    shadow_text(ax, 0.97, 0.97, f"FULL_SPAN, n={len(sample)}",
                transform=ax.transAxes, ha="right", va="top", fontsize=FS_ANNOT)
    save(fig, out_dir, "panel_f_trajectories")

    print(f"[{ds}] wrote 6 panels (crop n={n_crop}, frame0 nuclei={n_cells_frame0}, "
          f"drift={mag[-1]:.2f}px, traj n={len(sample)})")


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] or DATASETS
    for ds in targets:
        make_for(ds)
    print("\ndone ->", OUTBASE)
