"""
Residual coherent-drift (autofocus-jump) correction.

Second-pass drift correction applied AFTER the phase-correlation stage-drift
correction.  It removes the periodic whole-field lateral jumps introduced by
the microscope's automatic refocus (autofocus, AF) routine, which the
phase-correlation step cannot measure because the simultaneous focus change
collapses the correlation peak.

Principle
---------
For a confluent monolayer, real cell migration is (locally) isotropic, so the
MEDIAN frame-to-frame displacement of all cells is ~0.  A large, coherent
median displacement between two consecutive frames is therefore not biology —
it is a stage/optical jump shared by every cell.  We:

  1. match cells between consecutive frames (mutual nearest neighbour, gated),
  2. compute the median (dy, dx) displacement per transition,
  3. flag transitions whose |median shift| exceeds THRESHOLD_PX (default 1.0 px,
     i.e. ~1.1 um / 20 min = 3.3 um/hr of coherent motion — well above the real
     per-frame collective drift, ~0.2-0.5 px, and clearly separating the AF
     jumps at 1.1-2.8 px),
  4. subtract the flagged median shifts cumulatively from all later frames,
  5. leave NON-flagged frames untouched, so genuine collective migration on
     ordinary frames is preserved.

Only per-cell velocity / trajectory metrics change; mask-based wound metrics
are unaffected (they do not use centroids).

Outputs (writes into the given all_frames dir):
  centroids.csv                 - residual-corrected (overwrites; downstream reads this)
  centroids_phasecorr.csv       - backup of the phase-correlation-corrected input
  af_correction_log.csv         - per-transition diagnostics (shift, n, peak, flagged)
"""
from __future__ import annotations
import csv
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

THRESHOLD_PX = 1.0     # |median shift| above this (px) = coherent AF jump
MATCH_RADIUS = 12.0    # nn gate for frame-to-frame cell matching (px), = LAP max_dist
MIN_MATCH = 30         # need at least this many matched cells to trust a median


def _load_centroids(csv_path: Path):
    header = None
    per_frame: dict[int, list] = {}
    with open(csv_path) as f:
        header = next(f)
        for line in f:
            fr, lbl, y, x, a = line.rstrip("\n").split(",")
            per_frame.setdefault(int(fr), []).append([int(fr), lbl, float(y), float(x), a])
    return header, per_frame


def _load_peaks(drift_log: Path, nf: int):
    if not drift_log or not drift_log.exists():
        return None
    peaks = [np.nan] * nf
    for r in csv.DictReader(open(drift_log)):
        fr = int(r["frame"])
        if fr < nf:
            peaks[fr] = float(r["phase_corr_peak"])
    return peaks


def estimate_median_shifts(per_frame: dict[int, list], nf: int,
                            radius: float = MATCH_RADIUS):
    """Return list of (median_dy, median_dx, n_matched) for transitions t->t+1."""
    out = []
    for t in range(nf - 1):
        A = per_frame.get(t, []); B = per_frame.get(t + 1, [])
        if len(A) < MIN_MATCH or len(B) < MIN_MATCH:
            out.append((0.0, 0.0, 0)); continue
        Aa = np.array([(r[2], r[3]) for r in A])
        Bb = np.array([(r[2], r[3]) for r in B])
        tree = cKDTree(Bb)
        d, idx = tree.query(Aa, distance_upper_bound=radius)
        good = np.isfinite(d)
        if good.sum() < MIN_MATCH:
            out.append((0.0, 0.0, int(good.sum()))); continue
        dy = Bb[idx[good], 0] - Aa[good, 0]
        dx = Bb[idx[good], 1] - Aa[good, 1]
        out.append((float(np.median(dy)), float(np.median(dx)), int(good.sum())))
    return out


def run_residual_correction(seg_dir: Path, *, drift_log: Path | None = None,
                             threshold_px: float = THRESHOLD_PX,
                             radius: float = MATCH_RADIUS, verbose: bool = True):
    """Apply residual AF-jump correction to seg_dir/centroids.csv in place.

    Returns dict with n_flagged, flagged_frames, total_correction_px.
    """
    centroids_csv = seg_dir / "centroids.csv"
    header, per_frame = _load_centroids(centroids_csv)
    nf = max(per_frame) + 1
    shifts = estimate_median_shifts(per_frame, nf, radius)
    peaks = _load_peaks(drift_log, nf)

    mag = np.array([np.hypot(dy, dx) for dy, dx, _ in shifts])
    flagged = mag > threshold_px

    # cumulative correction: a flagged transition t shifts frames t+1..end
    C = np.zeros((nf, 2))
    cum = np.zeros(2)
    for t in range(nf - 1):
        if flagged[t]:
            cum = cum + np.array(shifts[t][:2])
        C[t + 1] = cum

    # backup phase-correlation-corrected centroids (once)
    backup = seg_dir / "centroids_phasecorr.csv"
    if not backup.exists():
        shutil.copy2(centroids_csv, backup)

    # apply and rewrite centroids.csv
    with open(centroids_csv, "w", newline="") as f:
        f.write(header)
        for fr in range(nf):
            for row in per_frame.get(fr, []):
                y = row[2] - C[fr, 0]
                x = row[3] - C[fr, 1]
                f.write(f"{row[0]},{row[1]},{y:.3f},{x:.3f},{row[4]}\n")

    # diagnostics log
    with open(seg_dir / "af_correction_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["transition_t", "median_dy_px", "median_dx_px", "shift_mag_px",
                    "n_matched", "phase_peak_tp1", "flagged",
                    "cum_dy_px", "cum_dx_px"])
        for t in range(nf - 1):
            dy, dx, n = shifts[t]
            pk = peaks[t + 1] if peaks is not None else ""
            w.writerow([t, f"{dy:+.4f}", f"{dx:+.4f}", f"{mag[t]:.4f}", n,
                        f"{pk:.4f}" if pk != "" else "",
                        bool(flagged[t]), f"{C[t+1,0]:+.4f}", f"{C[t+1,1]:+.4f}"])

    frames = [t for t in range(nf - 1) if flagged[t]]
    total = float(np.hypot(*C[-1]))
    if verbose:
        print(f"  residual AF correction: {len(frames)} flagged transitions "
              f"{frames}, total residual removed={total:.2f}px")
    return {"n_flagged": len(frames), "flagged_frames": frames,
            "total_correction_px": total}


if __name__ == "__main__":
    import sys
    run_residual_correction(Path(sys.argv[1]))
