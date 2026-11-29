"""
Measure stage-drift across a full time-lapse using phase correlation.

For each consecutive frame pair (t, t+1) we compute the rigid-translation
shift (dx, dy) via OpenCV phaseCorrelate.  Cumulative drift is the prefix
sum: cumulative[t] = shift_to_align_frame_t_back_to_frame_0.

Outputs (under results/<dataset>/):
  drift_log.csv             - per-frame {dx_step, dy_step, dx_cum, dy_cum, peak_response}
  preview/drift_plot.png    - dx_cum, dy_cum vs time + step magnitude

Usage:
    python measure_drift.py --dataset 20260526WH_nucleus
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected2")
DATA = ROOT / "Data"
RESULTS = ROOT / "results"


def measure_drift(ds_name: str, use_clahe: bool = True):
    data_dir = DATA / ds_name
    files = sorted([p for p in data_dir.iterdir() if p.suffix.lower() == ".bmp"])
    if not files:
        raise FileNotFoundError(f"no .bmp in {data_dir}")
    print(f"[{ds_name}] {len(files)} frames")

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16)) if use_clahe else None
    prev = None
    rows = []
    dx_cum = dy_cum = 0.0
    for i, p in enumerate(files):
        img = np.asarray(Image.open(p).convert("L"))
        if clahe is not None:
            img = clahe.apply(img)
        imgf = np.float32(img)
        if i == 0:
            rows.append((0, 0.0, 0.0, 0.0, 0.0, 1.0))
            prev = imgf
            continue
        (dx, dy), peak = cv2.phaseCorrelate(prev, imgf)
        dx_cum += dx
        dy_cum += dy
        rows.append((i, dx, dy, dx_cum, dy_cum, peak))
        prev = imgf
        if i % 10 == 0 or i == len(files) - 1:
            print(f"  frame {i:02d}  step=({dx:+.2f}, {dy:+.2f}) px   "
                  f"cum=({dx_cum:+.2f}, {dy_cum:+.2f}) px   peak={peak:.3f}")

    # write CSV
    out_dir = RESULTS / ds_name
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "drift_log.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "dx_step_px", "dy_step_px",
                    "dx_cum_px", "dy_cum_px", "phase_corr_peak"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:+.4f}", f"{r[2]:+.4f}",
                        f"{r[3]:+.4f}", f"{r[4]:+.4f}", f"{r[5]:.4f}"])
    print(f"wrote {csv_path}")

    # plot
    fr = [r[0] for r in rows]
    dxc = [r[3] for r in rows]; dyc = [r[4] for r in rows]
    dxs = [r[1] for r in rows]; dys = [r[2] for r in rows]
    mag_step = [float(np.hypot(r[1], r[2])) for r in rows]
    mag_cum = [float(np.hypot(r[3], r[4])) for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes[0, 0].plot(fr, dxc, "b-o", ms=3, label="dx_cum")
    axes[0, 0].plot(fr, dyc, "r-o", ms=3, label="dy_cum")
    axes[0, 0].axhline(0, color="k", lw=0.5)
    axes[0, 0].set_xlabel("frame"); axes[0, 0].set_ylabel("cumulative shift [px]")
    axes[0, 0].set_title("Cumulative drift relative to frame 0")
    axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(fr, mag_cum, "k-o", ms=3)
    axes[0, 1].set_xlabel("frame"); axes[0, 1].set_ylabel("|cum shift| [px]")
    axes[0, 1].set_title(f"Cumulative drift magnitude\n(final = {mag_cum[-1]:.1f} px ≈ {mag_cum[-1]*1.1:.1f} μm)")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(fr, dxs, "b-", lw=1, label="dx_step")
    axes[1, 0].plot(fr, dys, "r-", lw=1, label="dy_step")
    axes[1, 0].axhline(0, color="k", lw=0.5)
    axes[1, 0].set_xlabel("frame"); axes[1, 0].set_ylabel("step shift [px]")
    axes[1, 0].set_title("Per-frame shift (frame t-1 → t)")
    axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(fr, mag_step, "g-o", ms=3)
    axes[1, 1].set_xlabel("frame"); axes[1, 1].set_ylabel("|step shift| [px]")
    axes[1, 1].set_title(f"Per-frame shift magnitude\n(median = {np.median(mag_step[1:]):.2f} px, max = {max(mag_step):.2f} px)")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(f"{ds_name} — stage drift measured by phase correlation", fontsize=13)
    fig.tight_layout()
    plot_path = ROOT / "preview" / f"drift_{ds_name}.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"wrote {plot_path}")

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="20260526WH_nucleus")
    ap.add_argument("--no-clahe", action="store_true")
    args = ap.parse_args()
    measure_drift(args.dataset, use_clahe=not args.no_clahe)


if __name__ == "__main__":
    main()
