"""
Generate publication Methods figures for the ML-based nucleus tracing pipeline.

Outputs (figures/ at project root):
  fig_pipeline_schematic.{png,pdf}  - workflow flowchart (6 stages)
  fig_methods_panels.{png,pdf}      - real-data panels:
      (a) raw frame crop
      (b) CLAHE-enhanced crop
      (c) Cellpose-SAM instance outlines (same crop)
      (d) full-frame nucleus centroids with 0.8-mm ROI
      (e) cumulative stage drift (phase correlation)
      (f) representative single-nucleus trajectories, coloured by time

Representative dataset: 20260618WH.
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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.collections import LineCollection

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace")
V1 = ROOT / "analysis_drift_corrected"
V2 = ROOT / "analysis_drift_corrected2"
DS = "20260618WH"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

PX_UM = 1.1
DT_MIN = 20.0
IMG_W, IMG_H = 1920, 1080
CX, CY = IMG_W / 2.0, IMG_H / 2.0
ROI_PX = 0.8 * 1000.0 / PX_UM      # 727.3 px

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "font.family": "DejaVu Sans", "svg.fonttype": "none",
    "axes.linewidth": 0.8,
})


# ---------------------------------------------------------------------------
# Figure 1: workflow schematic
# ---------------------------------------------------------------------------
def fig_schematic():
    stages = [
        ("Time-lapse imaging",
         "Hoechst-stained nuclei\n1920x1080 px, 1.1 um/px, 20 min"),
        ("(1) Preprocess + ML segmentation",
         "CLAHE -> Cellpose-SAM (cpsam)\ninstance masks + (y,x) centroids"),
        ("(2) Stage-drift correction",
         "phase correlation (sub-pixel)\ncentroids -> frame-0 reference"),
        ("(3) Frame-to-frame tracking",
         "Hungarian/LAP nearest-neighbour\n+ gap closing (t -> t-2)"),
        ("(4) Division/fusion exclusion",
         "geometric endpoint test\nflag & drop non-identity tracks"),
        ("(5) ROI restriction (v2)",
         "0.8-mm central circle\nre-track on filtered nuclei"),
        ("(6) Quantification",
         "per-cell speed / linearity\nwound area, width, front velocity"),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 9.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, len(stages) * 2.0)
    ax.axis("off")
    n = len(stages)
    box_w, box_h = 8.6, 1.5
    x0 = (10 - box_w) / 2
    colors = ["#d9e8f5", "#cfe8d6", "#fde8c8", "#fde8c8", "#fde8c8",
              "#e7dcef", "#f6d4d4"]
    centers = []
    for i, (title, body) in enumerate(stages):
        yc = (n - i) * 2.0 - 1.0
        centers.append(yc)
        box = FancyBboxPatch((x0, yc - box_h / 2), box_w, box_h,
                             boxstyle="round,pad=0.06,rounding_size=0.18",
                             linewidth=1.0, edgecolor="#333333",
                             facecolor=colors[i])
        ax.add_patch(box)
        ax.text(5, yc + 0.32, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold")
        ax.text(5, yc - 0.33, body, ha="center", va="center",
                fontsize=8.6, color="#222222")
    for i in range(n - 1):
        a = FancyArrowPatch((5, centers[i] - box_h / 2),
                            (5, centers[i + 1] + box_h / 2),
                            arrowstyle="-|>", mutation_scale=14,
                            linewidth=1.3, color="#444444")
        ax.add_patch(a)
    ax.text(5, n * 2.0 - 0.15, "ML-based nucleus tracing pipeline",
            ha="center", va="center", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig_pipeline_schematic.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig_pipeline_schematic.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_pipeline_schematic")


# ---------------------------------------------------------------------------
# Figure 2: real-data panels
# ---------------------------------------------------------------------------
def outline_from_mask(mask):
    m = mask
    b = np.zeros_like(m, dtype=bool)
    b[:-1, :] |= m[:-1, :] != m[1:, :]
    b[1:, :] |= m[:-1, :] != m[1:, :]
    b[:, :-1] |= m[:, :-1] != m[:, 1:]
    b[:, 1:] |= m[:, :-1] != m[:, 1:]
    b &= m > 0
    return b


def load_meta():
    meta = {}
    with open(V2 / "results" / DS / "tracks" / "tracks_meta.csv") as f:
        for r in csv.DictReader(f):
            meta[int(r["track_id"])] = r
    return meta


def load_tracks():
    tr = {}
    with open(V2 / "results" / DS / "tracks" / "tracks.csv") as f:
        next(f)
        for line in f:
            tid, fr, _, y, x, _ = line.strip().split(",")
            tr.setdefault(int(tid), []).append((int(fr), float(y), float(x)))
    for tid in tr:
        tr[tid].sort()
    return tr


def fig_panels():
    raw_files = sorted((V1 / "Data" / DS).glob("*.bmp"))
    raw = np.asarray(Image.open(raw_files[0]).convert("L"))
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    enh = clahe.apply(raw)
    mask0 = np.load(V1 / "results" / DS / "all_frames" / "masks" / "mask_00.npy")
    n_cells_frame0 = int(mask0.max())

    # full-frame frame-0 centroids (drift-corrected, all detections, v1)
    cxs, cys = [], []
    with open(V1 / "results" / DS / "all_frames" / "centroids.csv") as f:
        next(f)
        for line in f:
            fr, _, y, x, _ = line.split(",")
            if int(fr) == 0:
                cys.append(float(y)); cxs.append(float(x))
    cxs = np.array(cxs); cys = np.array(cys)
    inside = (cxs - CX) ** 2 + (cys - CY) ** 2 <= ROI_PX ** 2

    # auto-pick a dense crop (most nuclei) inside the ROI for the seg. demo
    cw, ch = 256, 256
    best, cx0, cy0 = -1, int(CX - cw / 2), int(CY - ch / 2)
    for yy in range(0, IMG_H - ch, 80):
        for xx in range(0, IMG_W - cw, 80):
            wcx, wcy = xx + cw / 2, yy + ch / 2
            if (wcx - CX) ** 2 + (wcy - CY) ** 2 > (ROI_PX - 200) ** 2:
                continue
            cnt = int(((cxs >= xx) & (cxs < xx + cw) &
                       (cys >= yy) & (cys < yy + ch)).sum())
            if cnt > best:
                best, cx0, cy0 = cnt, xx, yy
    sl = (slice(cy0, cy0 + ch), slice(cx0, cx0 + cw))
    raw_c, enh_c, mask_c = raw[sl], enh[sl], mask0[sl]
    # contrast stretch for display (nuclei are dim)
    vlo, vhi = np.percentile(enh_c, [2, 99.5])
    rlo, rhi = np.percentile(raw_c, [2, 99.5])

    # drift
    dlog = list(csv.DictReader(open(V2 / "results" / DS / "drift_log.csv")))
    fr = np.array([int(r["frame"]) for r in dlog])
    t_hr = fr * DT_MIN / 60.0
    dxc = np.array([float(r["dx_cum_px"]) for r in dlog])
    dyc = np.array([float(r["dy_cum_px"]) for r in dlog])
    mag = np.hypot(dxc, dyc)

    # trajectories: FULL_SPAN, event-free
    meta = load_meta(); tracks = load_tracks()
    last_frame = fr.max()
    full = [tid for tid, m in meta.items()
            if int(m["first_frame"]) == 0 and int(m["last_frame"]) == last_frame
            and m["has_event"] == "False"]
    rng = np.random.default_rng(7)
    sample = list(rng.choice(full, size=min(45, len(full)), replace=False))

    # ---- layout ----
    fig = plt.figure(figsize=(13.5, 8.6))
    gs = fig.add_gridspec(2, 3, hspace=0.28, wspace=0.22)

    def style_img(ax, title):
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])

    def scalebar(ax, length_um, cw_px, ch_px, color="white"):
        L = length_um / PX_UM
        x1 = cw_px * 0.06; y1 = ch_px * 0.92
        ax.plot([x1, x1 + L], [y1, y1], color=color, lw=3, solid_capstyle="butt")
        ax.text(x1 + L / 2, y1 - ch_px * 0.035, f"{length_um:g} um",
                color=color, ha="center", va="bottom", fontsize=8.5)

    n_crop = int(mask_c.max() if mask_c.max() else 0)
    n_crop = len(np.unique(mask_c)) - 1

    # (a) raw crop
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(raw_c, cmap="gray", vmin=rlo, vmax=rhi)
    style_img(ax, "(a) Raw nuclei (crop)")
    scalebar(ax, 50, cw, ch)

    # (b) CLAHE crop
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(enh_c, cmap="gray", vmin=vlo, vmax=vhi)
    style_img(ax, "(b) CLAHE-enhanced")
    scalebar(ax, 50, cw, ch)

    # (c) outlines
    ax = fig.add_subplot(gs[0, 2])
    disp = np.clip((enh_c.astype(np.float32) - vlo) / max(vhi - vlo, 1) * 255,
                   0, 255).astype(np.uint8)
    rgb = np.stack([disp] * 3, -1)
    bnd = outline_from_mask(mask_c)
    rgb[bnd] = [255, 40, 40]
    ax.imshow(rgb); style_img(ax, f"(c) Cellpose-SAM outlines (n={n_crop})")
    scalebar(ax, 50, cw, ch)

    # (d) centroids + ROI
    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(cxs[~inside], cys[~inside], s=2, c="#b0b0b0",
               label=f"excluded ({(~inside).sum()})")
    ax.scatter(cxs[inside], cys[inside], s=2, c="#1f6fb2",
               label=f"in ROI ({inside.sum()})")
    ax.add_patch(Circle((CX, CY), ROI_PX, fill=False, ec="crimson",
                        lw=1.6, ls="--"))
    ax.add_patch(plt.Rectangle((cx0, cy0), cw, ch, fill=False,
                               ec="orange", lw=1.2))
    ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0); ax.set_aspect("equal")
    ax.set_title(f"(d) Frame-0 centroids + 0.8-mm ROI\n(n={n_cells_frame0} nuclei)")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower right", fontsize=7.5, markerscale=3, framealpha=0.9)

    # (e) drift
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(t_hr, dxc, "-", color="#1f6fb2", label="cumulative dx")
    ax.plot(t_hr, dyc, "-", color="#d1701a", label="cumulative dy")
    ax.plot(t_hr, mag, "-", color="#444", lw=1.8, label="|cumulative|")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("time [hr]"); ax.set_ylabel("stage drift [px]")
    ax.set_title(f"(e) Measured stage drift\n(final |cum| = {mag[-1]:.2f} px = {mag[-1]*PX_UM:.2f} um)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # (f) trajectories coloured by time
    ax = fig.add_subplot(gs[1, 2])
    cmap = plt.cm.viridis
    for tid in sample:
        seq = np.array([(f_, x_, y_) for f_, y_, x_ in tracks[tid]])
        f_, xs_, ys_ = seq[:, 0], seq[:, 1], seq[:, 2]
        pts = np.column_stack([xs_, ys_]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, norm=plt.Normalize(0, last_frame),
                            linewidth=1.1, alpha=0.85)
        lc.set_array(f_[:-1])
        ax.add_collection(lc)
    ax.add_patch(Circle((CX, CY), ROI_PX, fill=False, ec="crimson",
                        lw=1.4, ls="--"))
    ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"(f) Single-nucleus trajectories\n(FULL_SPAN, n={len(sample)} shown)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, last_frame * DT_MIN / 60.0))
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("time [hr]", fontsize=8.5)

    fig.savefig(OUT / "fig_methods_panels.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig_methods_panels.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_methods_panels")


if __name__ == "__main__":
    fig_schematic()
    fig_panels()
    print("done ->", OUT)
