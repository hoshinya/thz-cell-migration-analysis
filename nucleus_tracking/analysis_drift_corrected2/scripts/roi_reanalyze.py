"""
ROI-restricted re-analysis (version 2).

Re-runs the per-cell / wound / speed / leading-edge analysis for every
dataset, but restricting the cells subject to analysis to those whose
(drift-corrected) centroid lies within ROI_MM of the image centre.

Heavy stages are reused from v1/v4:
  - Cellpose segmentation masks  -> referenced via a directory junction (v1)
  - drift_log.csv                -> copied from v1 (drift is global, unchanged)
  - centroids                    -> read from v4 (= phase-correlation drift
    correction PLUS residual autofocus-jump correction), ROI-filtered,
    written to v2.  Run analysis_drift_corrected4/scripts/residual_reanalyze.py
    first for any new dataset.
  - af_correction_log.csv        -> copied from v4 (provenance)

Then the lightweight stages are re-run on the filtered data:
  - build_tracks   (forward LAP on ROI centroids -> tracks confined to ROI)
  - analyze_tracks (per-cell, speed timecourse, plots; wound metrics use the
                    full-frame masks and are therefore unchanged from v1)

NOTE on interpretation:
  * The 0.8-mm restriction selects which *cells* (detections) enter the
    velocity analysis. A track that wanders outside the ROI ends at the
    boundary (re-tracking on the filtered detections).
  * Wound area / width / front velocity are mask-based geometric measures and
    remain full-frame (they describe the wound, not the tracked cells).

Centre = image centre (IMG_W/2, IMG_H/2). ROI radius = ROI_MM / PX_UM px.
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
V2 = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected2")
V4 = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected4")

PX_UM = 1.1
IMG_W, IMG_H = 1920, 1080
CX, CY = IMG_W / 2.0, IMG_H / 2.0      # image centre
ROI_MM = 0.8
ROI_PX = ROI_MM * 1000.0 / PX_UM       # 727.3 px
R2 = ROI_PX * ROI_PX

CFG = RA.NUCLEUS_CFG


def junction(target: Path, source: Path):
    """Create a Windows directory junction target -> source (no admin needed)."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(target), str(source)],
                   check=True, capture_output=True)


def filter_centroids(v1_csv: Path, v2_csv: Path):
    """Copy v1 centroids -> v2 keeping only rows inside the ROI circle.
    Returns (kept, total, n_frames)."""
    v2_csv.parent.mkdir(parents=True, exist_ok=True)
    kept = total = 0
    max_fr = -1
    with open(v1_csv) as fin, open(v2_csv, "w", newline="") as fout:
        header = fin.readline()
        fout.write(header)
        for line in fin:
            fr, lbl, y, x, a = line.rstrip("\n").split(",")
            total += 1
            yy = float(y); xx = float(x)
            if (xx - CX) ** 2 + (yy - CY) ** 2 <= R2:
                fout.write(line)
                kept += 1
                if int(fr) > max_fr:
                    max_fr = int(fr)
    return kept, total, max_fr + 1


def process(ds: str):
    print(f"\n=== {ds} ===")
    v1_ds = V1 / "results" / ds
    v4_ds = V4 / "results" / ds
    v2_ds = V2 / "results" / ds
    seg2 = v2_ds / "all_frames"
    trk2 = v2_ds / "tracks"
    ana2 = v2_ds / "analysis"

    # 1) ROI-filter the v4 (phase-corr + residual-AF-corrected) centroids
    src = v4_ds / "all_frames" / "centroids.csv"
    if not src.exists():
        print(f"  SKIP — no v4 centroids; run "
              f"analysis_drift_corrected4/scripts/residual_reanalyze.py {ds} first")
        return None
    kept, total, n_frames = filter_centroids(src, seg2 / "centroids.csv")
    print(f"  centroids (v4 AF-corrected): {kept:,}/{total:,} kept inside ROI "
          f"({kept/total*100:.1f}%), n_frames={n_frames}")

    # 2) masks junction (reuse v1) + copy logs (provenance)
    junction(seg2 / "masks", v1_ds / "all_frames" / "masks")
    if (v1_ds / "drift_log.csv").exists():
        shutil.copy2(v1_ds / "drift_log.csv", v2_ds / "drift_log.csv")
    if (v4_ds / "all_frames" / "af_correction_log.csv").exists():
        shutil.copy2(v4_ds / "all_frames" / "af_correction_log.csv",
                     seg2 / "af_correction_log.csv")

    # 3) re-track on ROI centroids
    trk_stats = build_tracks(seg2, trk2, n_frames=n_frames, cfg=CFG)
    print(f"  tracks: {trk_stats}")

    # 4) re-analyze (per-cell + wound[full masks] + speed + plots)
    sample_mask = np.load(seg2 / "masks" / "mask_00.npy")
    summary = analyze_tracks(seg2, trk2, ana2, n_frames=n_frames, cfg=CFG,
                             img_shape=sample_mask.shape, dataset_label=ds)
    return summary


def main():
    datasets = sorted([p.name for p in (V4 / "results").iterdir()
                       if p.is_dir() and ("WH" in p.name)
                       and (p / "all_frames" / "centroids.csv").exists()])
    print(f"ROI = {ROI_MM} mm = {ROI_PX:.1f} px around centre ({CX:.0f},{CY:.0f})")
    print(f"source: v4 residual-AF-corrected centroids")
    print(f"datasets: {datasets}")

    summaries = []
    for ds in datasets:
        s = process(ds)
        if s:
            summaries.append(s)

    # cross-dataset comparison (reuse run_all helper; it reads v2 paths)
    RA.RESULTS = V2 / "results"   # ensure comparison reads/writes v2
    cmp_dir = V2 / "results" / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    RA.make_comparison(summaries, cmp_dir)
    print(f"\nwrote comparison to {cmp_dir}")


if __name__ == "__main__":
    main()
