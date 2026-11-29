"""
Run the full wound-healing pipeline on every dataset under Data/ and
produce a cross-dataset comparison report.

Usage:
    python run_all.py [--force] [--cpu]

By default re-uses any existing intermediate outputs (skips
segmentation/tracking when results/<dataset>/all_frames/centroids.csv exists).
Pass --force to redo everything.

Outputs:
    results/<dataset>/...           - per-dataset outputs (same as before)
    results/comparison/             - cross-dataset summary table & figures
        comparison.csv              - one row per dataset
        comparison.md               - human-readable markdown table
        wound_timeseries_grid.png   - one panel per dataset
        speed_timecourse_grid.png   - one panel per dataset
        speed_box_compare.png       - box plot of per-cell speed by dataset
        front_velocity_bar.png      - bar chart of front velocity
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# allow "python run_all.py" from anywhere
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pipeline import CONFIG, Config, run_dataset  # noqa: E402

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected2")
DATA = ROOT / "Data"
RESULTS = ROOT / "results"


# Nucleus-staining is now the standard modality.  We override the default
# Config so that any dataset under Data/ uses the nucleus-tuned parameters
# unless a specific entry below says otherwise.
NUCLEUS_CFG = Config(
    px_um=1.1, dt_min=20.0,
    cellpose_diameter=20, cellpose_flow_threshold=0.4,
    cellpose_cellprob_threshold=0.0,
    max_dist_px=12.0, max_dist_gap_px=18.0, event_radius_px=18.0,
    block_px=60, wound_block_threshold=0.05, cell_block_threshold=0.10,
)
CONFIG = NUCLEUS_CFG  # override module-level default

DATASET_CONFIGS: dict[str, Config] = {
    # add per-dataset overrides here when the imaging differs from
    # the NUCLEUS_CFG defaults
    "20260526WH": NUCLEUS_CFG,
    "20260526WH_nucleus": NUCLEUS_CFG,
}


def cfg_for(name: str) -> Config:
    return DATASET_CONFIGS.get(name, CONFIG)


def discover_datasets(data_dir: Path) -> list[Path]:
    """Return all subdirectories that contain at least one image file."""
    out = []
    for p in sorted(data_dir.iterdir()):
        if not p.is_dir():
            continue
        has_img = any(q.suffix.lower() in (".bmp", ".tif", ".tiff", ".png", ".jpg", ".jpeg")
                      for q in p.iterdir())
        if has_img:
            out.append(p)
    return out


def make_comparison(summaries: list[dict], out_dir: Path) -> None:
    """Aggregate per-dataset summaries into CSV + markdown + figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # CSV
    cols = [
        "dataset", "n_frames", "total_hr",
        "wound_area_mm2_init", "wound_area_mm2_final", "closure_um2_per_hr",
        "wound_width_um_init", "wound_width_um_final", "front_velocity_um_per_hr",
        "n_tracks_present_at_last", "n_tracks_full_span",
        "ALL_LAST_speed_mean", "ALL_LAST_speed_median",
        "FULL_SPAN_speed_mean", "FULL_SPAN_speed_median",
    ]
    rows = []
    for s in summaries:
        rows.append({
            "dataset": s["dataset"],
            "n_frames": s["n_frames"],
            "total_hr": round(s["total_hr"], 2),
            "wound_area_mm2_init": round(s["wound_area_mm2_init"], 4),
            "wound_area_mm2_final": round(s["wound_area_mm2_final"], 4),
            "closure_um2_per_hr": round(s["closure_um2_per_hr"], 0),
            "wound_width_um_init": round(s["wound_width_um_init"], 0)
                                   if not np.isnan(s["wound_width_um_init"]) else "",
            "wound_width_um_final": round(s["wound_width_um_final"], 0)
                                    if not np.isnan(s["wound_width_um_final"]) else "",
            "front_velocity_um_per_hr": round(s["front_velocity_um_per_hr"], 2)
                                          if not np.isnan(s["front_velocity_um_per_hr"]) else "",
            "n_tracks_present_at_last": s["n_tracks_present_at_last"],
            "n_tracks_full_span": s["n_tracks_full_span"],
            "ALL_LAST_speed_mean": round(s["ALL_LAST_mean_speed_umh"]["mean"], 2),
            "ALL_LAST_speed_median": round(s["ALL_LAST_mean_speed_umh"]["median"], 2),
            "FULL_SPAN_speed_mean": round(s["FULL_SPAN_mean_speed_umh"]["mean"], 2),
            "FULL_SPAN_speed_median": round(s["FULL_SPAN_mean_speed_umh"]["median"], 2),
        })
    with open(out_dir / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {out_dir / 'comparison.csv'}")

    # Markdown table
    lines = ["# Cross-dataset comparison", ""]
    lines.append("## Per-dataset summary")
    lines.append("")
    lines.append("| dataset | frames | hr | wound 0→T [mm²] | closure [μm²/hr] | width 0→T [μm] | front v [μm/hr] | n_clean / n_full | speed median [μm/hr] |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['n_frames']} | {r['total_hr']} | "
            f"{r['wound_area_mm2_init']} → {r['wound_area_mm2_final']} | "
            f"{int(r['closure_um2_per_hr']):,} | "
            f"{r['wound_width_um_init']} → {r['wound_width_um_final']} | "
            f"{r['front_velocity_um_per_hr']} | "
            f"{r['n_tracks_present_at_last']} / {r['n_tracks_full_span']} | "
            f"ALL {r['ALL_LAST_speed_median']}  / FULL {r['FULL_SPAN_speed_median']} |"
        )
    (out_dir / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_dir / 'comparison.md'}")

    # wound_timeseries grid
    ncols = 2
    nrows = (len(summaries) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4 * nrows), squeeze=False)
    for i, s in enumerate(summaries):
        ax = axes[i // ncols, i % ncols]
        wm_path = RESULTS / s["dataset"] / "analysis" / "wound_metrics.csv"
        import csv as _csv
        rows_ = list(_csv.DictReader(open(wm_path)))
        t = np.array([float(r["time_hr"]) for r in rows_])
        wa = np.array([float(r["wound_area_um2"]) for r in rows_]) / 1e6
        ax.plot(t, wa, "o-", color="steelblue")
        ax.set_title(f"{s['dataset']}  (front v ≈ {s['front_velocity_um_per_hr']:.1f} μm/hr)")
        ax.set_xlabel("time [hr]"); ax.set_ylabel("wound area [mm²]")
        ax.grid(True, alpha=0.3)
    # hide unused panels
    for j in range(len(summaries), nrows * ncols):
        axes[j // ncols, j % ncols].axis("off")
    fig.tight_layout(); fig.savefig(out_dir / "wound_timeseries_grid.png", dpi=110); plt.close(fig)
    print(f"wrote wound_timeseries_grid.png")

    # speed timecourse grid
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4 * nrows), squeeze=False)
    for i, s in enumerate(summaries):
        ax = axes[i // ncols, i % ncols]
        stc = RESULTS / s["dataset"] / "analysis" / "speed_timecourse.csv"
        rows_ = list(_csv.DictReader(open(stc)))
        t = np.array([float(r["time_hr"]) for r in rows_])
        mean = np.array([float(r["mean_umh"]) if r["mean_umh"] else np.nan for r in rows_])
        sem = np.array([float(r["sem_umh"]) if r["sem_umh"] else 0.0 for r in rows_])
        ax.errorbar(t, mean, yerr=sem, fmt="o-", capsize=2, color="darkorange")
        ax.set_title(f"{s['dataset']}  speed (mean ± SEM)")
        ax.set_xlabel("time [hr]"); ax.set_ylabel("mean speed [μm/hr]")
        ax.grid(True, alpha=0.3)
    for j in range(len(summaries), nrows * ncols):
        axes[j // ncols, j % ncols].axis("off")
    fig.tight_layout(); fig.savefig(out_dir / "speed_timecourse_grid.png", dpi=110); plt.close(fig)
    print(f"wrote speed_timecourse_grid.png")

    # per-cell speed box plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 5.5))
    labels = []; data = []
    for s in summaries:
        pcm = RESULTS / s["dataset"] / "analysis" / "per_cell_metrics.csv"
        rows_ = list(_csv.DictReader(open(pcm)))
        vals = [float(r["mean_speed_umh"]) for r in rows_ if r["cohort"] == "ALL_LAST"]
        data.append(vals); labels.append(s["dataset"])
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("salmon"); patch.set_alpha(0.6)
    for median in bp["medians"]:
        median.set_color("crimson"); median.set_linewidth(1.5)
    ax.set_ylabel("mean speed [μm/hr]  (ALL_LAST cohort)")
    ax.set_title("Per-cell speed distribution by dataset")
    ax.grid(True, alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout(); fig.savefig(out_dir / "speed_box_compare.png", dpi=120); plt.close(fig)
    print(f"wrote speed_box_compare.png")

    # front velocity bar chart
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    fv = [s["front_velocity_um_per_hr"] for s in summaries]
    labels_ = [s["dataset"] for s in summaries]
    bars = ax.bar(labels_, fv, color="steelblue", alpha=0.8)
    # also overlay per-cell median speed for comparison
    pc_med = [s["ALL_LAST_mean_speed_umh"]["median"] for s in summaries]
    ax.plot(labels_, pc_med, "o-", color="crimson", label="per-cell median speed (ALL_LAST)")
    for b, v in zip(bars, fv):
        ax.annotate(f"{v:.2f}", xy=(b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=10, color="navy")
    ax.set_ylabel("velocity [μm/hr]")
    ax.set_title("Front velocity (bars) vs per-cell median speed (line) by dataset")
    ax.grid(True, alpha=0.3, axis="y"); ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout(); fig.savefig(out_dir / "front_velocity_bar.png", dpi=120); plt.close(fig)
    print(f"wrote front_velocity_bar.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="re-run segmentation/tracking even if outputs exist")
    ap.add_argument("--cpu", action="store_true", help="disable GPU")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="only run these dataset names (default: all under Data/)")
    args = ap.parse_args()

    datasets = discover_datasets(DATA)
    if args.datasets:
        datasets = [d for d in datasets if d.name in args.datasets]
    print(f"datasets found: {[d.name for d in datasets]}")

    t_total = time.time()
    model_obj = None
    summaries = []
    for d in datasets:
        try:
            ds_cfg = cfg_for(d.name)
            if ds_cfg is not CONFIG:
                print(f"[{d.name}] using overridden config "
                      f"(dt={ds_cfg.dt_min} min, diameter={ds_cfg.cellpose_diameter})")
            s, model_obj = run_dataset(d, RESULTS, cfg=ds_cfg,
                                        model_obj=model_obj,
                                        gpu=not args.cpu,
                                        skip_existing=not args.force)
            summaries.append(s)
        except Exception as e:
            print(f"[{d.name}] ERROR: {e!r}")
            raise

    # serialize summaries
    cmp_dir = RESULTS / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    with open(cmp_dir / "summaries.json", "w") as f:
        json.dump(summaries, f, indent=2, default=str)

    make_comparison(summaries, cmp_dir)
    print(f"\nall datasets done in {time.time() - t_total:.1f}s")


if __name__ == "__main__":
    main()
