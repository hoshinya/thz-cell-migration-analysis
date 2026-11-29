"""
No-drift-correction re-analysis (version 3).

Re-runs the per-cell / wound / speed / leading-edge analysis for every dataset
WITHOUT stage-drift correction, using the full image field (no ROI).  This is
the direct counterpart of v1 (analysis_drift_corrected): same Cellpose
segmentation, same parameters, the ONLY difference is that the raw
(uncorrected) centroids are tracked instead of the drift-corrected ones.

Heavy stages are reused from v1 (never re-run):
  - Cellpose segmentation masks  -> referenced via a directory junction
  - raw centroids (pre-correction) -> read from v1 `centroids_raw.csv`,
                                       copied verbatim to v3 `centroids.csv`

Then the lightweight stages are re-run on the uncorrected detections:
  - build_tracks   (forward LAP on raw centroids)
  - analyze_tracks (per-cell, speed timecourse, plots, wound metrics)

Interpretation:
  * Wound area / width / front velocity are mask-based geometric measures and
    are therefore IDENTICAL to v1 (they do not depend on centroid coordinates).
  * Only the per-cell velocity statistics change: any residual stage drift adds
    a coherent apparent displacement to every nucleus, inflating path length and
    mean speed.  Comparing v3 (here) with v1 isolates that drift contribution.
"""
from __future__ import annotations
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pipeline import build_tracks, analyze_tracks  # noqa: E402
import run_all as RA  # noqa: E402  (provides NUCLEUS_CFG, make_comparison)

V1 = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected")
V3 = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected3")

CFG = RA.NUCLEUS_CFG


def junction(target: Path, source: Path):
    """Create a Windows directory junction target -> source (no admin needed)."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(target), str(source)],
                   check=True, capture_output=True)


def n_frames_of(centroids_csv: Path) -> int:
    max_fr = -1
    with open(centroids_csv) as f:
        next(f)
        for line in f:
            fr = int(line.split(",", 1)[0])
            if fr > max_fr:
                max_fr = fr
    return max_fr + 1


def process(ds: str):
    print(f"\n=== {ds} ===")
    v1_ds = V1 / "results" / ds
    v3_ds = V3 / "results" / ds
    seg3 = v3_ds / "all_frames"
    trk3 = v3_ds / "tracks"
    ana3 = v3_ds / "analysis"
    seg3.mkdir(parents=True, exist_ok=True)

    # 1) copy RAW (uncorrected) centroids verbatim -> v3 centroids.csv
    raw_csv = v1_ds / "all_frames" / "centroids_raw.csv"
    if not raw_csv.exists():
        print(f"  SKIP — no centroids_raw.csv in v1 (was drift correction run?)")
        return None
    shutil.copy2(raw_csv, seg3 / "centroids.csv")
    n_frames = n_frames_of(seg3 / "centroids.csv")
    n_det = sum(1 for _ in open(seg3 / "centroids.csv")) - 1
    print(f"  raw centroids: {n_det:,} detections, n_frames={n_frames} "
          f"(NO drift correction)")

    # 2) masks junction (reuse v1) — needed for wound metrics
    junction(seg3 / "masks", v1_ds / "all_frames" / "masks")

    # 3) track on raw centroids
    trk_stats = build_tracks(seg3, trk3, n_frames=n_frames, cfg=CFG)
    print(f"  tracks: {trk_stats}")

    # 4) analyze (per-cell + wound[full masks] + speed + plots)
    sample_mask = np.load(seg3 / "masks" / "mask_00.npy")
    summary = analyze_tracks(seg3, trk3, ana3, n_frames=n_frames, cfg=CFG,
                             img_shape=sample_mask.shape, dataset_label=ds)
    return summary


def main():
    datasets = sorted([p.name for p in (V1 / "results").iterdir()
                       if p.is_dir() and ("WH" in p.name)
                       and (p / "all_frames" / "centroids_raw.csv").exists()])
    print("v3 = NO drift correction, full field")
    print(f"datasets: {datasets}")

    summaries = []
    for ds in datasets:
        s = process(ds)
        if s:
            summaries.append(s)

    # cross-dataset comparison (reuse run_all helper; point it at v3 paths)
    RA.RESULTS = V3 / "results"
    cmp_dir = V3 / "results" / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    RA.make_comparison(summaries, cmp_dir)
    print(f"\nwrote comparison to {cmp_dir}")


if __name__ == "__main__":
    main()
