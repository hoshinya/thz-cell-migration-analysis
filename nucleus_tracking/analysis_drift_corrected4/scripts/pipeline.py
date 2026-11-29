"""
Reusable pipeline for Wound Healing assay quantification.

Each public function takes explicit paths so the same code can be applied
to any dataset without editing module-level constants.  The four stages are:

    segment_frames(...)   -> masks/*.npy, centroids.csv, outlines/*.png
    build_tracks(...)     -> tracks.csv, tracks_meta.csv
    analyze_tracks(...)   -> per_cell_metrics.csv, wound_metrics.csv,
                              speed_timecourse.csv, plots/*.png, summary.txt
    run_dataset(...)      -> convenience driver that calls all three.

Parameters that were tuned on the 20260423WH dataset are hardcoded as
module defaults (see CONFIG) but every function accepts overrides.
"""
from __future__ import annotations

import csv
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


# =====================================================================
# Defaults — validated on 20260423WH (HeLa, membrane stain, 1.1 um/px)
# =====================================================================
@dataclass
class Config:
    px_um: float = 1.1                  # spatial calibration
    dt_min: float = 61.0                # frame interval in minutes
    # Cellpose-SAM
    cellpose_diameter: int = 30
    cellpose_flow_threshold: float = 0.7
    cellpose_cellprob_threshold: float = -1.0
    cellpose_clahe_clip: float = 2.5
    cellpose_clahe_tile: int = 16
    # LAP tracking
    max_dist_px: float = 25.0
    max_dist_gap_px: float = 35.0
    event_radius_px: float = 30.0
    # wound area metric
    block_px: int = 60
    wound_block_threshold: float = 0.10
    cell_block_threshold: float = 0.20


CONFIG = Config()


# =====================================================================
# Stage 1 — segmentation
# =====================================================================
def segment_frames(input_dir: Path, output_dir: Path, *,
                   cfg: Config = CONFIG, gpu: bool = True,
                   model_obj=None) -> dict:
    """Run Cellpose-SAM with CLAHE preprocess on every BMP/TIF/PNG in
    ``input_dir`` (sorted alphabetically).  Returns a dict of summary stats.

    ``model_obj`` allows callers to share one loaded Cellpose model across
    many datasets to avoid repeated model loading.
    """
    import cv2
    from cellpose import models

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "masks").mkdir(parents=True, exist_ok=True)
    (output_dir / "outlines").mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in input_dir.iterdir()
                    if p.suffix.lower() in (".bmp", ".tif", ".tiff", ".png", ".jpg", ".jpeg")])
    if not files:
        raise FileNotFoundError(f"no image files found in {input_dir}")

    clahe = cv2.createCLAHE(clipLimit=cfg.cellpose_clahe_clip,
                            tileGridSize=(cfg.cellpose_clahe_tile,
                                          cfg.cellpose_clahe_tile))

    if model_obj is None:
        print(f"[{input_dir.name}] loading Cellpose-SAM (gpu={gpu})...")
        t0 = time.time()
        model_obj = models.CellposeModel(gpu=gpu)
        print(f"[{input_dir.name}]   model loaded in {time.time()-t0:.1f}s, "
              f"device={model_obj.device}")

    rows = []
    t_start = time.time()
    for i, path in enumerate(files):
        raw = np.asarray(Image.open(path).convert("L"))
        img = clahe.apply(raw)
        t0 = time.time()
        masks, _, _ = model_obj.eval(
            img,
            diameter=cfg.cellpose_diameter,
            flow_threshold=cfg.cellpose_flow_threshold,
            cellprob_threshold=cfg.cellpose_cellprob_threshold,
            normalize=True,
        )
        dt = time.time() - t0
        masks = masks.astype(np.int32)
        n = int(masks.max())

        # centroids by weighted bincount (fast)
        ys, xs = np.indices(masks.shape)
        flat = masks.ravel()
        counts = np.bincount(flat, minlength=n + 1).astype(np.float64)
        sum_y = np.bincount(flat, weights=ys.ravel(), minlength=n + 1)
        sum_x = np.bincount(flat, weights=xs.ravel(), minlength=n + 1)
        for lbl in range(1, n + 1):
            cnt = counts[lbl]
            if cnt == 0:
                continue
            rows.append((i, lbl, sum_y[lbl] / cnt, sum_x[lbl] / cnt, int(cnt)))

        np.save(output_dir / "masks" / f"mask_{i:02d}.npy", masks)
        Image.fromarray(_outline_overlay(raw, masks)).save(
            output_dir / "outlines" / f"outline_{i:02d}.png")
        print(f"[{input_dir.name}]   frame {i:02d}  cells={n:5d}  elapsed={dt:.1f}s")

    with open(output_dir / "centroids.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "label", "y_px", "x_px", "area_px"])
        for r in rows:
            w.writerow([r[0], r[1], f"{r[2]:.3f}", f"{r[3]:.3f}", r[4]])

    summary = {
        "n_frames": len(files),
        "n_detections": len(rows),
        "n_cells_per_frame": [
            sum(1 for r in rows if r[0] == i) for i in range(len(files))
        ],
        "elapsed_s": round(time.time() - t_start, 1),
    }
    with open(output_dir / "segmentation_summary.txt", "w") as f:
        f.write(f"n_frames {summary['n_frames']}\n")
        f.write(f"n_detections {summary['n_detections']}\n")
        f.write(f"elapsed_s {summary['elapsed_s']}\n")
        for i, c in enumerate(summary["n_cells_per_frame"]):
            f.write(f"frame_{i:02d} cells={c}\n")
    print(f"[{input_dir.name}] done segmentation: {summary['n_frames']} frames, "
          f"{summary['n_detections']:,} detections, "
          f"{summary['elapsed_s']:.1f}s")
    return summary, model_obj


def _outline_overlay(img: np.ndarray, masks: np.ndarray) -> np.ndarray:
    m = masks
    b = np.zeros_like(m, dtype=bool)
    b[:-1, :] |= m[:-1, :] != m[1:, :]
    b[1:, :]  |= m[:-1, :] != m[1:, :]
    b[:, :-1] |= m[:, :-1] != m[:, 1:]
    b[:, 1:]  |= m[:, :-1] != m[:, 1:]
    b &= m > 0
    rgb = np.stack([img, img, img], axis=-1)
    rgb[b] = [255, 50, 50]
    return rgb


# =====================================================================
# Stage 2 — tracking
# =====================================================================
def build_tracks(seg_dir: Path, output_dir: Path, *, n_frames: int,
                 cfg: Config = CONFIG) -> dict:
    """Link centroids forward with Hungarian assignment and gap closing.

    Writes tracks.csv and tracks_meta.csv into ``output_dir``.
    """
    from scipy.optimize import linear_sum_assignment

    output_dir.mkdir(parents=True, exist_ok=True)

    # load centroids per frame
    per_frame = defaultdict(list)
    area = defaultdict(dict)
    with open(seg_dir / "centroids.csv") as f:
        next(f)
        for line in f:
            fr, lbl, y, x, a = line.strip().split(",")
            fr = int(fr); lbl = int(lbl)
            per_frame[fr].append((lbl, float(y), float(x)))
            area[fr][lbl] = int(a)
    per_frame = {fr: np.array(items, dtype=np.float64) for fr, items in per_frame.items()}

    def lap(prev_xy, curr_xy, max_dist):
        if len(prev_xy) == 0 or len(curr_xy) == 0:
            return np.full(len(curr_xy), -1, dtype=int)
        d = np.sqrt(((curr_xy[:, None, :] - prev_xy[None, :, :]) ** 2).sum(axis=-1))
        big = max_dist * 1000 + 1
        cost = np.where(d > max_dist, big, d)
        row_ind, col_ind = linear_sum_assignment(cost)
        out = np.full(len(curr_xy), -1, dtype=int)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] >= big:
                continue
            out[r] = c
        return out

    last_frame = n_frames - 1
    cell_track: dict[tuple[int, int], int] = {}
    tracks: dict[int, list[tuple[int, int]]] = {}
    next_tid = 0

    if 0 in per_frame:
        for lbl, _, _ in per_frame[0]:
            tracks[next_tid] = [(0, int(lbl))]
            cell_track[(0, int(lbl))] = next_tid
            next_tid += 1

    for f in range(1, n_frames):
        curr = per_frame.get(f, np.empty((0, 3)))
        prev = per_frame.get(f - 1, np.empty((0, 3)))
        if len(curr) == 0:
            continue
        assign = lap(prev[:, 1:3], curr[:, 1:3], cfg.max_dist_px)
        for i, j in enumerate(assign):
            lbl_curr = int(curr[i, 0])
            if j >= 0:
                lbl_prev = int(prev[j, 0])
                tid = cell_track[(f - 1, lbl_prev)]
                tracks[tid].append((f, lbl_curr))
                cell_track[(f, lbl_curr)] = tid

        # gap closing
        if f >= 2:
            unlinked = [i for i, j in enumerate(assign) if j == -1]
            if unlinked:
                prev2 = per_frame.get(f - 2, np.empty((0, 3)))
                continued = set()
                for lbl_fm1, _, _ in per_frame.get(f - 1, np.empty((0, 3))):
                    tid = cell_track.get((f - 1, int(lbl_fm1)))
                    if tid is None:
                        continue
                    for ff, ll in tracks[tid]:
                        if ff == f - 2:
                            continued.add(int(ll))
                            break
                elig = np.array([(lbl, y, x) for lbl, y, x in prev2
                                 if int(lbl) not in continued])
                if len(elig):
                    curr_unl = curr[unlinked]
                    asn2 = lap(elig[:, 1:3], curr_unl[:, 1:3], cfg.max_dist_gap_px)
                    for k, j in enumerate(asn2):
                        if j < 0:
                            continue
                        lbl_curr = int(curr_unl[k, 0])
                        lbl_prev2 = int(elig[j, 0])
                        tid = cell_track[(f - 2, lbl_prev2)]
                        tracks[tid].append((f, lbl_curr))
                        cell_track[(f, lbl_curr)] = tid

        # seed unmatched
        for i in range(len(curr)):
            lbl_curr = int(curr[i, 0])
            if (f, lbl_curr) not in cell_track:
                tracks[next_tid] = [(f, lbl_curr)]
                cell_track[(f, lbl_curr)] = next_tid
                next_tid += 1

    centroid = {}
    for f, arr in per_frame.items():
        for lbl, y, x in arr:
            centroid[(f, int(lbl))] = (float(y), float(x))

    meta = []
    for tid, seq in tracks.items():
        seq.sort()
        first_frame = seq[0][0]; last = seq[-1][0]
        fy, fx = centroid[seq[0]]
        ly, lx = centroid[seq[-1]]
        meta.append({"track_id": tid,
                     "first_frame": first_frame, "last_frame": last,
                     "n_frames": len(seq),
                     "first_y": fy, "first_x": fx, "last_y": ly, "last_x": lx,
                     "present_at_last": last == last_frame})

    # event detection
    starts = defaultdict(list)
    ends = defaultdict(list)
    for m in meta:
        if m["first_frame"] > 0:
            starts[m["first_frame"]].append(m)
        if m["last_frame"] < last_frame:
            ends[m["last_frame"]].append(m)

    flagged: set[int] = set()
    R2 = cfg.event_radius_px ** 2
    for m in meta:
        if m["first_frame"] == 0:
            continue
        f0 = m["first_frame"]
        for fe in (f0 - 1, f0 - 2):
            if fe < 0: continue
            for em in ends.get(fe, []):
                if em["track_id"] == m["track_id"]:
                    continue
                dy = em["last_y"] - m["first_y"]; dx = em["last_x"] - m["first_x"]
                if dy * dy + dx * dx <= R2:
                    flagged.add(m["track_id"]); flagged.add(em["track_id"])
    for f0, ms in starts.items():
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                dy = ms[i]["first_y"] - ms[j]["first_y"]
                dx = ms[i]["first_x"] - ms[j]["first_x"]
                if dy * dy + dx * dx <= R2:
                    flagged.add(ms[i]["track_id"]); flagged.add(ms[j]["track_id"])
    for fe, ms in ends.items():
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                dy = ms[i]["last_y"] - ms[j]["last_y"]
                dx = ms[i]["last_x"] - ms[j]["last_x"]
                if dy * dy + dx * dx <= R2:
                    flagged.add(ms[i]["track_id"]); flagged.add(ms[j]["track_id"])

    for m in meta:
        m["has_event"] = m["track_id"] in flagged

    # write
    with open(output_dir / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "frame", "label", "y_px", "x_px", "area_px"])
        for tid, seq in tracks.items():
            for fr, lbl in seq:
                y, x = centroid[(fr, lbl)]
                w.writerow([tid, fr, lbl, f"{y:.3f}", f"{x:.3f}", area[fr][lbl]])

    cols = ["track_id", "first_frame", "last_frame", "n_frames",
            "first_y", "first_x", "last_y", "last_x",
            "present_at_last", "has_event"]
    with open(output_dir / "tracks_meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for m in meta:
            w.writerow({k: m[k] for k in cols})

    n_present = sum(1 for m in meta if m["present_at_last"])
    n_clean = sum(1 for m in meta if m["present_at_last"] and not m["has_event"])
    n_full = sum(1 for m in meta
                 if m["first_frame"] == 0 and m["last_frame"] == last_frame
                 and not m["has_event"])
    return {"total_tracks": len(meta), "present_at_last": n_present,
            "clean_at_last": n_clean, "full_span": n_full}


# =====================================================================
# Stage 3 — analysis
# =====================================================================
def analyze_tracks(seg_dir: Path, trk_dir: Path, output_dir: Path, *,
                   n_frames: int, cfg: Config = CONFIG,
                   img_shape: tuple[int, int] = (1080, 1920),
                   dataset_label: str = "") -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    DT_HR = cfg.dt_min / 60.0
    PX_UM = cfg.px_um
    H, W = img_shape
    last_frame = n_frames - 1

    # load tracks
    tracks = defaultdict(list)
    with open(trk_dir / "tracks.csv") as f:
        next(f)
        for line in f:
            tid, fr, _, y, x, a = line.strip().split(",")
            tracks[int(tid)].append((int(fr), float(y), float(x), int(a)))
    for tid in tracks:
        tracks[tid].sort(key=lambda r: r[0])

    meta = {}
    with open(trk_dir / "tracks_meta.csv") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            tid = int(row["track_id"])
            meta[tid] = {
                "first_frame": int(row["first_frame"]),
                "last_frame": int(row["last_frame"]),
                "present_at_last": row["present_at_last"] == "True",
                "has_event": row["has_event"] == "True",
            }

    cohort_all = [tid for tid, m in meta.items()
                  if m["present_at_last"] and not m["has_event"]]
    cohort_full = [tid for tid in cohort_all
                   if meta[tid]["first_frame"] == 0
                   and meta[tid]["last_frame"] == last_frame]

    def compute_per_cell(ids, tag):
        rows = []
        for tid in ids:
            seq = tracks[tid]
            frames = np.array([r[0] for r in seq])
            ys = np.array([r[1] for r in seq])
            xs = np.array([r[2] for r in seq])
            areas = np.array([r[3] for r in seq])
            f0, f1 = frames.min(), frames.max()
            full = np.arange(f0, f1 + 1)
            if len(full) != len(frames):
                ys = np.interp(full, frames, ys)
                xs = np.interp(full, frames, xs)
                areas = np.interp(full, frames, areas)
                frames = full
            net_disp = np.hypot(ys[-1] - ys[0], xs[-1] - xs[0]) * PX_UM
            steps = np.hypot(np.diff(ys), np.diff(xs)) * PX_UM
            path = float(steps.sum())
            dur = (frames[-1] - frames[0]) * DT_HR
            mean_speed = path / dur if dur > 0 else 0.0
            net_speed = net_disp / dur if dur > 0 else 0.0
            lin = net_disp / path if path > 0 else 0.0
            rows.append({"track_id": tid, "cohort": tag,
                         "first_frame": int(frames[0]), "last_frame": int(frames[-1]),
                         "n_frames": int(len(frames)),
                         "start_x_um": float(xs[0] * PX_UM),
                         "start_y_um": float(ys[0] * PX_UM),
                         "end_x_um": float(xs[-1] * PX_UM),
                         "end_y_um": float(ys[-1] * PX_UM),
                         "net_disp_um": float(net_disp),
                         "path_len_um": path,
                         "duration_hr": float(dur),
                         "mean_speed_umh": float(mean_speed),
                         "net_speed_umh": float(net_speed),
                         "linearity": float(lin),
                         "mean_area_um2": float(areas.mean() * PX_UM ** 2)})
        return rows

    pc_all = compute_per_cell(cohort_all, "ALL_LAST")
    pc_full = compute_per_cell(cohort_full, "FULL_SPAN")
    per_cell = pc_all + pc_full

    if per_cell:
        cols = list(per_cell[0].keys())
        with open(output_dir / "per_cell_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in per_cell:
                w.writerow(r)

    # wound metrics
    wound = []
    for fr in range(n_frames):
        mask = np.load(seg_dir / "masks" / f"mask_{fr:02d}.npy")
        binmask = mask > 0
        coverage = float(binmask.mean())
        BLOCK = cfg.block_px
        sub = binmask.astype(np.float32)
        cs = np.cumsum(np.cumsum(sub, axis=0), axis=1)
        cs = np.pad(cs, ((1, 0), (1, 0)))
        nyb = H // BLOCK; nxb = W // BLOCK
        def boxavg(y0, y1, x0, x1):
            return (cs[y1, x1] - cs[y0, x1] - cs[y1, x0] + cs[y0, x0]) / ((y1 - y0) * (x1 - x0))
        dens = np.zeros((nyb, nxb), dtype=np.float32)
        for iy in range(nyb):
            for ix in range(nxb):
                dens[iy, ix] = boxavg(iy * BLOCK, (iy + 1) * BLOCK,
                                       ix * BLOCK, (ix + 1) * BLOCK)
        wound_blocks = dens < cfg.wound_block_threshold
        wound_area = wound_blocks.sum() * BLOCK * BLOCK * PX_UM ** 2

        # Per-column wound width = vertical extent of wound blocks in that column.
        # 0 when the column is fully covered (closed).
        col_widths = []
        for ix in range(nxb):
            col_wound = wound_blocks[:, ix]
            if not col_wound.any():
                col_widths.append(0.0)
                continue
            # contiguous run of wound blocks (handles multi-segment columns by
            # taking from first to last)
            idx = np.where(col_wound)[0]
            run_blocks = idx[-1] - idx[0] + 1
            col_widths.append(run_blocks * BLOCK * PX_UM)
        ww = float(np.median(col_widths)) if col_widths else float("nan")
        wound.append({"frame": fr, "time_hr": fr * DT_HR,
                      "n_cells": int(mask.max()),
                      "cell_coverage_frac": coverage,
                      "wound_area_um2": float(wound_area),
                      "wound_width_um": float(ww) if not np.isnan(ww) else float("nan")})

    with open(output_dir / "wound_metrics.csv", "w", newline="") as f:
        cols = list(wound[0].keys())
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in wound:
            w.writerow(r)

    # speed timecourse
    per_t = defaultdict(list)
    for tid, seq in tracks.items():
        if meta[tid]["has_event"]:
            continue
        for k in range(1, len(seq)):
            f0, y0, x0, _ = seq[k - 1]
            f1, y1, x1, _ = seq[k]
            gap = f1 - f0
            d_um = np.hypot(y1 - y0, x1 - x0) * PX_UM
            per_t[f0].append(d_um / (gap * DT_HR))

    with open(output_dir / "speed_timecourse.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_start_frame", "time_hr", "n", "mean_umh", "sem_umh",
                    "median_umh", "p25_umh", "p75_umh"])
        for t in range(n_frames - 1):
            v = np.array(per_t.get(t, []))
            if len(v) >= 2:
                w.writerow([t, f"{t*DT_HR:.3f}", int(len(v)),
                            f"{v.mean():.3f}", f"{v.std(ddof=1)/np.sqrt(len(v)):.3f}",
                            f"{np.median(v):.3f}", f"{np.percentile(v,25):.3f}",
                            f"{np.percentile(v,75):.3f}"])
            else:
                w.writerow([t, f"{t*DT_HR:.3f}", len(v), "", "", "", "", ""])

    # summary
    def stats(vals):
        v = np.array(vals)
        return {"n": int(len(v)),
                "median": float(np.median(v)),
                "mean": float(v.mean()),
                "std": float(v.std()),
                "p25": float(np.percentile(v, 25)),
                "p75": float(np.percentile(v, 75))} if len(v) else \
               {"n": 0, "median": float("nan"), "mean": float("nan"),
                "std": float("nan"), "p25": float("nan"), "p75": float("nan")}

    wa0 = wound[0]["wound_area_um2"] / 1e6
    wa_last = wound[-1]["wound_area_um2"] / 1e6
    total_hr = wound[-1]["time_hr"]
    closure_um2_per_hr = (wa0 - wa_last) * 1e6 / total_hr if total_hr > 0 else float("nan")
    ww0 = wound[0]["wound_width_um"]; ww_last = wound[-1]["wound_width_um"]
    front_v = (ww0 - ww_last) / total_hr / 2.0 if total_hr > 0 and not np.isnan(ww0) else float("nan")

    summary = {
        "dataset": dataset_label,
        "n_frames": n_frames,
        "total_hr": total_hr,
        "n_tracks_present_at_last": len(cohort_all),
        "n_tracks_full_span": len(cohort_full),
        "ALL_LAST_mean_speed_umh": stats([r["mean_speed_umh"] for r in pc_all]),
        "FULL_SPAN_mean_speed_umh": stats([r["mean_speed_umh"] for r in pc_full]),
        "wound_area_mm2_init": float(wa0),
        "wound_area_mm2_final": float(wa_last),
        "closure_um2_per_hr": float(closure_um2_per_hr),
        "wound_width_um_init": float(ww0) if not np.isnan(ww0) else float("nan"),
        "wound_width_um_final": float(ww_last) if not np.isnan(ww_last) else float("nan"),
        "front_velocity_um_per_hr": float(front_v),
    }

    with open(output_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"dataset: {dataset_label}\n")
        f.write(f"n_frames: {n_frames}  total: {total_hr:.1f} hr\n\n")
        f.write(f"ALL_LAST n={len(cohort_all)}\n")
        for k, v in summary["ALL_LAST_mean_speed_umh"].items():
            f.write(f"  mean_speed {k}: {v:.3f}\n" if isinstance(v, float) else f"  mean_speed {k}: {v}\n")
        f.write(f"\nFULL_SPAN n={len(cohort_full)}\n")
        for k, v in summary["FULL_SPAN_mean_speed_umh"].items():
            f.write(f"  mean_speed {k}: {v:.3f}\n" if isinstance(v, float) else f"  mean_speed {k}: {v}\n")
        f.write(f"\nwound_area: {wa0:.4f} mm^2 -> {wa_last:.4f} mm^2 (over {total_hr:.1f} hr)\n")
        f.write(f"closure_rate: {closure_um2_per_hr:.0f} um^2/hr\n")
        f.write(f"wound_width: {ww0:.0f} -> {ww_last:.0f} um\n")
        f.write(f"front_velocity (per side): {front_v:.2f} um/hr\n")

    # plots
    _make_plots(per_cell, wound, tracks, meta, cohort_all, cohort_full,
                output_dir / "plots", dataset_label, cfg, n_frames, img_shape)

    return summary


def _make_plots(per_cell, wound, tracks, meta, cohort_all, cohort_full,
                plots_dir, label, cfg, n_frames, img_shape):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    DT_HR = cfg.dt_min / 60.0
    PX_UM = cfg.px_um
    plots_dir.mkdir(parents=True, exist_ok=True)

    # wound time series
    t = np.array([w["time_hr"] for w in wound])
    wa = np.array([w["wound_area_um2"] for w in wound]) / 1e6
    cov = np.array([w["cell_coverage_frac"] for w in wound]) * 100
    nc = np.array([w["n_cells"] for w in wound])
    ww = np.array([w["wound_width_um"] for w in wound])
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ax[0, 0].plot(t, wa, "o-"); ax[0, 0].set(xlabel="time [hr]", ylabel="wound area [mm²]",
                                              title=f"{label}  wound area")
    ax[0, 1].plot(t, cov, "o-", color="seagreen")
    ax[0, 1].set(xlabel="time [hr]", ylabel="coverage [%]", title="cell coverage")
    ax[1, 0].plot(t, nc, "o-", color="crimson")
    ax[1, 0].set(xlabel="time [hr]", ylabel="# cells", title="cell count")
    ax[1, 1].plot(t, ww, "o-", color="purple")
    ax[1, 1].set(xlabel="time [hr]", ylabel="wound width [μm]", title="wound width")
    for a in ax.ravel(): a.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "wound_timeseries.png", dpi=120); plt.close(fig)

    # per-cell distributions
    pc_all = [r for r in per_cell if r["cohort"] == "ALL_LAST"]
    pc_full = [r for r in per_cell if r["cohort"] == "FULL_SPAN"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for cohort, color, lbl in [(pc_full, "steelblue", f"FULL_SPAN n={len(pc_full)}"),
                                (pc_all,  "salmon",    f"ALL_LAST n={len(pc_all)}")]:
        if cohort:
            axes[0].hist([r["mean_speed_umh"] for r in cohort], bins=40,
                          alpha=0.6, color=color, label=lbl, density=True)
            axes[1].hist([r["linearity"] for r in cohort], bins=30,
                          alpha=0.6, color=color, label=lbl, density=True)
    axes[0].set(xlabel="mean speed [μm/hr]", ylabel="density",
                title=f"{label}  per-cell speed")
    axes[1].set(xlabel="linearity", ylabel="density",
                title="per-cell linearity")
    for a in axes: a.legend()
    fig.tight_layout(); fig.savefig(plots_dir / "per_cell_distributions.png", dpi=120); plt.close(fig)

    # speed time course
    per_t = defaultdict(list)
    for tid, seq in tracks.items():
        if meta[tid]["has_event"]:
            continue
        for k in range(1, len(seq)):
            f0, y0, x0, _ = seq[k - 1]
            f1, y1, x1, _ = seq[k]
            gap = f1 - f0
            per_t[f0].append(np.hypot(y1 - y0, x1 - x0) * PX_UM / (gap * DT_HR))
    times = np.arange(n_frames - 1) * DT_HR
    means = np.array([np.mean(per_t.get(t_, [np.nan])) for t_ in range(n_frames - 1)])
    sems = np.array([np.std(per_t.get(t_, []), ddof=1) / np.sqrt(max(len(per_t.get(t_, [])), 1))
                     for t_ in range(n_frames - 1)])
    fig, ax = plt.subplots(1, 1, figsize=(11, 5))
    ax.errorbar(times, means, yerr=sems, fmt="o-", capsize=2, lw=1.6, color="darkorange",
                 label="EVENT_FREE")
    ax.set(xlabel="time [hr]", ylabel="mean speed [μm/hr]",
            title=f"{label}  mean cell speed vs time")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(plots_dir / "speed_timecourse.png", dpi=120); plt.close(fig)


# =====================================================================
# Driver
# =====================================================================
def run_dataset(input_dir: Path, output_root: Path, *,
                cfg: Config = CONFIG, model_obj=None, gpu: bool = True,
                skip_existing: bool = True, drift_correct: bool = True):
    """Run all stages on a single dataset.

    Stages:
      1. Cellpose segmentation       -> all_frames/centroids.csv + masks/
      2. Stage-drift correction      -> drift_log.csv + centroids overwritten
      3. Hungarian LAP tracking      -> tracks/{tracks, tracks_meta}.csv
      4. Per-cell + wound + plots    -> analysis/*

    Drift correction (stage 2) is mandatory by default: microscope stage
    drift inflates apparent cell velocity and corrupts division/event
    detection.  Pass ``drift_correct=False`` only if you have already
    pre-aligned the raw frames.
    """
    name = input_dir.name
    seg_dir = output_root / name / "all_frames"
    trk_dir = output_root / name / "tracks"
    ana_dir = output_root / name / "analysis"

    t_total = time.time()
    # ---- Stage 1: segmentation ----
    if skip_existing and (seg_dir / "centroids.csv").exists():
        print(f"[{name}] segmentation already exists, skipping")
    else:
        seg_summary, model_obj = segment_frames(
            input_dir, seg_dir, cfg=cfg, gpu=gpu, model_obj=model_obj)

    # auto-detect n_frames from centroids
    with open(seg_dir / "centroids.csv") as f:
        next(f)
        n_frames = max(int(line.split(",")[0]) for line in f) + 1

    # ---- Stage 2: drift correction ----
    drift_log_path = output_root / name / "drift_log.csv"
    if drift_correct:
        # Only re-measure if drift_log doesn't exist or centroids look uncorrected.
        if skip_existing and drift_log_path.exists() and \
           (seg_dir / "centroids_raw.csv").exists():
            print(f"[{name}] drift already corrected (drift_log.csv + centroids_raw.csv present)")
        else:
            print(f"[{name}] measuring + applying stage drift...")
            from drift_correction import run_drift_correction
            run_drift_correction(input_dir, seg_dir)

    # ---- Stage 3: tracking ----
    if skip_existing and (trk_dir / "tracks.csv").exists():
        print(f"[{name}] tracks already exist, skipping")
    else:
        trk_stats = build_tracks(seg_dir, trk_dir, n_frames=n_frames, cfg=cfg)
        print(f"[{name}] tracks: {trk_stats}")

    # ---- Stage 4: analysis ----
    sample_mask = np.load(seg_dir / "masks" / "mask_00.npy")
    img_shape = sample_mask.shape

    summary = analyze_tracks(seg_dir, trk_dir, ana_dir,
                              n_frames=n_frames, cfg=cfg,
                              img_shape=img_shape, dataset_label=name)
    print(f"[{name}] total elapsed: {time.time() - t_total:.1f}s")
    return summary, model_obj
