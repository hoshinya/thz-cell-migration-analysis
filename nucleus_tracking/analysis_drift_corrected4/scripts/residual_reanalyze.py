"""
Residual AF-jump-corrected re-analysis (version 4).

v4 = v1 (phase-correlation drift correction, full field) PLUS a second-pass
residual coherent-drift correction that removes the periodic autofocus (AF)
lateral jumps (see residual_drift_correction.py).

Heavy stages are reused from v1 (never re-run):
  - Cellpose segmentation masks           -> referenced via a directory junction
  - phase-correlation-corrected centroids -> read from v1 centroids.csv, then
                                             residual-corrected and written to v4

Then the lightweight stages are re-run on the residual-corrected detections:
  - residual AF-jump correction (residual_drift_correction.run_residual_correction)
  - build_tracks / analyze_tracks

Wound area / width / front velocity are mask-based and identical to v1; only the
per-cell velocity statistics change (the AF spikes are removed).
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
from residual_drift_correction import run_residual_correction  # noqa: E402
import run_all as RA  # noqa: E402

V1 = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected")
V4 = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected4")
CFG = RA.NUCLEUS_CFG


def junction(target: Path, source: Path):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(target), str(source)],
                   check=True, capture_output=True)


def n_frames_of(csv_path: Path) -> int:
    mx = -1
    with open(csv_path) as f:
        next(f)
        for line in f:
            fr = int(line.split(",", 1)[0])
            mx = max(mx, fr)
    return mx + 1


def process(ds: str):
    print(f"\n=== {ds} ===")
    v1_ds = V1 / "results" / ds
    v4_ds = V4 / "results" / ds
    seg4 = v4_ds / "all_frames"
    trk4 = v4_ds / "tracks"
    ana4 = v4_ds / "analysis"
    seg4.mkdir(parents=True, exist_ok=True)

    # 1) start from v1's phase-correlation-corrected centroids
    v1_cent = v1_ds / "all_frames" / "centroids.csv"
    if not v1_cent.exists():
        print("  SKIP — no v1 centroids"); return None
    shutil.copy2(v1_cent, seg4 / "centroids.csv")
    if (v1_ds / "drift_log.csv").exists():
        shutil.copy2(v1_ds / "drift_log.csv", v4_ds / "drift_log.csv")

    # 2) residual AF-jump correction (in place on seg4/centroids.csv)
    stats = run_residual_correction(seg4, drift_log=v4_ds / "drift_log.csv")

    # 3) masks junction (reuse v1)
    junction(seg4 / "masks", v1_ds / "all_frames" / "masks")

    n_frames = n_frames_of(seg4 / "centroids.csv")

    # 4) re-track on residual-corrected centroids
    trk_stats = build_tracks(seg4, trk4, n_frames=n_frames, cfg=CFG)
    print(f"  tracks: {trk_stats}")

    # 5) analyze
    sample_mask = np.load(seg4 / "masks" / "mask_00.npy")
    summary = analyze_tracks(seg4, trk4, ana4, n_frames=n_frames, cfg=CFG,
                             img_shape=sample_mask.shape, dataset_label=ds)
    summary["af_flagged"] = stats["n_flagged"]
    return summary


def main():
    only = sys.argv[1:] or None
    datasets = sorted([p.name for p in (V1 / "results").iterdir()
                       if p.is_dir() and ("WH" in p.name)
                       and (p / "all_frames" / "centroids.csv").exists()])
    if only:
        datasets = [d for d in datasets if d in only]
    print("v4 = phase-corr drift + residual AF-jump correction")
    print(f"datasets: {datasets}")

    summaries = []
    for ds in datasets:
        s = process(ds)
        if s:
            summaries.append(s)

    RA.RESULTS = V4 / "results"
    cmp_dir = V4 / "results" / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    RA.make_comparison(summaries, cmp_dir)
    print(f"\nwrote comparison to {cmp_dir}")


if __name__ == "__main__":
    main()
