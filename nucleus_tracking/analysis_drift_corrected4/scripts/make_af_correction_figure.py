"""
Before/after figure for the residual AF-jump correction (20260712WH).

(a) mean cell speed vs time: v1 (phase-corr only) vs v4 (+ residual AF corr),
    with flagged AF frames marked.
(b) per-transition median |shift| (the coherent-drift signal) with threshold.
(c) phase-correlation peak vs time (focus-change indicator).
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace")
V1 = ROOT / "analysis_drift_corrected"
V4 = ROOT / "analysis_drift_corrected4"
import sys
DS = sys.argv[1] if len(sys.argv) > 1 else "20260712WH"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
DT = 20 / 60.0

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "font.family": "DejaVu Sans",
                     "svg.fonttype": "none"})


def load_speed(p):
    t, m = [], []
    for r in csv.DictReader(open(p)):
        if r["mean_umh"]:
            t.append(float(r["time_hr"])); m.append(float(r["mean_umh"]))
    return np.array(t), np.array(m)


def main():
    t1, m1 = load_speed(V1 / "results" / DS / "analysis" / "speed_timecourse.csv")
    t4, m4 = load_speed(V4 / "results" / DS / "analysis" / "speed_timecourse.csv")

    log = list(csv.DictReader(open(V4 / "results" / DS / "all_frames" / "af_correction_log.csv")))
    tt = np.array([int(r["transition_t"]) for r in log]) * DT
    shift = np.array([float(r["shift_mag_px"]) for r in log])
    peak = np.array([float(r["phase_peak_tp1"]) if r["phase_peak_tp1"] else np.nan for r in log])
    flagged = np.array([r["flagged"] == "True" for r in log])
    fl_t = tt[flagged]

    fig, ax = plt.subplots(3, 1, figsize=(11, 11), sharex=True)

    # (a) speed before/after
    for x in fl_t:
        ax[0].axvline(x, color="0.85", lw=6, zorder=0)
    ax[0].plot(t1, m1, "o-", color="crimson", ms=4, lw=1.3,
               label="v1: phase-corr only (AF spikes)")
    ax[0].plot(t4, m4, "o-", color="steelblue", ms=4, lw=1.3,
               label="v4: + residual AF correction")
    ax[0].set_ylabel("mean cell speed [µm/hr]")
    ax[0].set_title(f"{DS}  —  autofocus-jump correction")
    ax[0].legend(loc="upper left"); ax[0].grid(True, alpha=0.3)
    ax[0].annotate("grey bands = flagged AF frames (every ~6 frames = 2 h)",
                   xy=(0.98, 0.03), xycoords="axes fraction", ha="right",
                   fontsize=9, color="0.35")

    # (b) coherent shift magnitude
    for x in fl_t:
        ax[1].axvline(x, color="0.85", lw=6, zorder=0)
    ax[1].plot(tt, shift, "o-", color="darkorange", ms=4, lw=1.2)
    ax[1].axhline(1.0, color="k", ls="--", lw=1, label="threshold = 1.0 px")
    ax[1].set_ylabel("median cell shift [px]\n(coherent whole-field)")
    ax[1].legend(loc="upper left"); ax[1].grid(True, alpha=0.3)

    # (c) phase-correlation peak
    for x in fl_t:
        ax[2].axvline(x, color="0.85", lw=6, zorder=0)
    ax[2].plot(tt, peak, "o-", color="seagreen", ms=4, lw=1.2)
    ax[2].axhline(0.25, color="k", ls="--", lw=1, label="low-peak = focus change")
    ax[2].set_ylabel("phase-corr peak\n(image registration quality)")
    ax[2].set_xlabel("time [hr]")
    ax[2].legend(loc="upper right"); ax[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / f"fig_af_correction_{DS}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"fig_af_correction_{DS}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote fig_af_correction_{DS}.png/pdf")
    print(f"v1 max={m1.max():.2f}  v4 max={m4.max():.2f}  "
          f"v1 std={m1.std():.2f}  v4 std={m4.std():.2f}")


if __name__ == "__main__":
    main()
