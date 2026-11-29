"""
Combine selected horizontal_velocity_profile_*.csv files into a grand-average
16-strip horizontal speed profile.

Per strip it computes:
  - pooled mean  = sum_i(mean_i * n_i) / sum_i(n_i)   (weighted by cell-steps;
                   this is the true mean over ALL cell-steps from ALL files)
  - simple mean  = mean over datasets (equal weight per dataset)

Also reports the single grand mean speed over every cell-step in every file.

Usage:
  # explicit set of files (recommended when mixing frame ranges):
  python horizontal_velocity_combined.py --out-name groupB \
      --csv 20260526WH/analysis/horizontal_velocity_profile_f000-069.csv \
            20260527WH/analysis/horizontal_velocity_profile_f000-070.csv ...
  # or auto-discover ALL profile CSVs (default):
  python horizontal_velocity_combined.py

Outputs (results/comparison/):
  horizontal_velocity_combined[_<out-name>].png / .csv
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected2")
RESULTS = ROOT / "results"
IMG_W = 1920


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="*", default=None,
                    help="explicit profile CSV paths (absolute, or relative to results/). "
                         "If omitted, all horizontal_velocity_profile*.csv are pooled.")
    ap.add_argument("--out-name", default=None,
                    help="suffix for output filenames, e.g. 'groupB'")
    args = ap.parse_args()

    if args.csv:
        files = []
        for c in args.csv:
            p = Path(c)
            if not p.is_absolute():
                p = RESULTS / c
            if not p.exists():
                raise FileNotFoundError(p)
            files.append(p)
    else:
        files = sorted(RESULTS.glob("*/analysis/horizontal_velocity_profile*.csv"))
    if not files:
        print("no horizontal_velocity_profile*.csv found")
        return
    suffix = f"_{args.out_name}" if args.out_name else ""

    # each entry: label -> {strip: (n, mean)}
    datasets = []
    for p in files:
        ds = p.parts[-3]  # results/<ds>/analysis/<file>
        tag = p.stem.replace("horizontal_velocity_profile", "").strip("_") or "f020-073"
        label = f"{ds} [{tag}]"
        rows = list(csv.DictReader(open(p)))
        n_strips = len(rows)
        means = np.full(n_strips, np.nan)
        ns = np.zeros(n_strips, dtype=np.int64)
        for r in rows:
            i = int(r["strip"])
            ns[i] = int(r["n_steps"])
            means[i] = float(r["mean_umh"]) if r["mean_umh"] else np.nan
        datasets.append({"label": label, "ds": ds, "tag": tag,
                         "n": ns, "mean": means, "n_strips": n_strips})
        print(f"loaded {label}: {n_strips} strips, {ns.sum():,} steps, "
              f"overall mean {np.nansum(means*ns)/ns.sum():.2f} um/hr")

    n_strips = datasets[0]["n_strips"]
    assert all(d["n_strips"] == n_strips for d in datasets), "strip counts differ"

    # per-strip pooled (weighted by n) and simple (equal-weight) means
    sum_wn = np.zeros(n_strips)   # sum(mean*n)
    sum_n = np.zeros(n_strips)    # sum(n)
    stack_means = np.vstack([d["mean"] for d in datasets])  # (n_ds, n_strips)
    for d in datasets:
        sum_wn += np.nan_to_num(d["mean"] * d["n"])
        sum_n += d["n"]
    pooled = sum_wn / sum_n
    simple = np.nanmean(stack_means, axis=0)
    simple_sd = np.nanstd(stack_means, axis=0, ddof=1)

    grand = sum_wn.sum() / sum_n.sum()
    print(f"\n=== GRAND MEAN over all {int(sum_n.sum()):,} cell-steps "
          f"in {len(datasets)} files: {grand:.3f} um/hr ===")
    print(f"  (simple mean of the {len(datasets)} dataset overall-means: "
          f"{np.mean([np.nansum(d['mean']*d['n'])/d['n'].sum() for d in datasets]):.3f})")

    print("\nper-strip combined (left -> right):")
    print(f"  {'strip':>5} {'pooled':>7} {'simple':>7} {'sd':>6} {'n_total':>9}")
    for i in range(n_strips):
        print(f"  {i:5d} {pooled[i]:7.2f} {simple[i]:7.2f} {simple_sd[i]:6.2f} {int(sum_n[i]):9d}")

    sw = IMG_W / n_strips
    xc = (np.arange(n_strips) + 0.5) * sw

    # --- figure ---
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[1.2, 1])

    # top: each dataset profile (thin) + combined (thick)
    ax = axes[0]
    cmap = plt.cm.tab10(np.linspace(0, 1, len(datasets)))
    for d, c in zip(datasets, cmap):
        ax.plot(xc, d["mean"], "o-", color=c, lw=1.2, ms=4, alpha=0.7,
                label=d["label"])
    ax.plot(xc, pooled, "k-s", lw=2.6, ms=6,
            label=f"COMBINED pooled mean (grand={grand:.2f})")
    ax.set_xlim(0, IMG_W)
    ax.set_xlabel("horizontal position [px]  (left → right)")
    ax.set_ylabel("mean cell speed [μm/hr]")
    ax.set_title("Horizontal speed profile — all datasets + combined average")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    axb = ax.twiny(); axb.set_xlim(0, n_strips)
    axb.set_xticks(np.arange(n_strips) + 0.5)
    axb.set_xticklabels(range(n_strips), fontsize=8)
    axb.set_xlabel("strip index", fontsize=9)

    # bottom: combined profile as bars (pooled) + simple-mean ± SD overlay
    ax = axes[1]
    colors = plt.cm.turbo((pooled - np.nanmin(pooled)) /
                          (np.nanmax(pooled) - np.nanmin(pooled) + 1e-9))
    ax.bar(xc, pooled, width=sw * 0.9, color=colors, edgecolor="black",
           linewidth=0.5, alpha=0.9, label="pooled mean (n-weighted)")
    ax.errorbar(xc, simple, yerr=simple_sd, fmt="k_", ms=14, capsize=4,
                lw=1.5, label="simple mean ± SD (across datasets)")
    ax.axhline(grand, color="crimson", ls=":", lw=1.4,
               label=f"grand mean = {grand:.2f}")
    for i in range(n_strips):
        ax.text(xc[i], pooled[i] + 0.15, f"{pooled[i]:.1f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xlim(0, IMG_W)
    ax.set_xlabel("horizontal position [px]  (left → right)")
    ax.set_ylabel("mean cell speed [μm/hr]")
    ax.set_title(f"Combined horizontal profile (pooled over {len(datasets)} datasets, "
                 f"{int(sum_n.sum()):,} cell-steps)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(fontsize=9)

    fig.tight_layout()
    out_png = RESULTS / "comparison" / f"horizontal_velocity_combined{suffix}.png"
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {out_png}")

    out_csv = RESULTS / "comparison" / f"horizontal_velocity_combined{suffix}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        cols = ["strip", "x_center_px", "pooled_mean_umh", "simple_mean_umh",
                "simple_sd_umh", "n_total"]
        cols += [f"mean_{d['ds']}" for d in datasets]
        w.writerow(cols)
        for i in range(n_strips):
            row = [i, f"{xc[i]:.1f}", f"{pooled[i]:.3f}", f"{simple[i]:.3f}",
                   f"{simple_sd[i]:.3f}", int(sum_n[i])]
            row += [f"{d['mean'][i]:.3f}" for d in datasets]
            w.writerow(row)
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
