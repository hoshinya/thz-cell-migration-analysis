"""
Parameter sweep on a 600x600 crop of frame 29.
Goal: capture more flat/dim cells that the default run missed.

Tested axes:
- preprocessing: none / CLAHE / gamma=0.5
- flow_threshold: 0.4 (default), 0.7
- cellprob_threshold: 0.0 (default), -1.0, -2.0

Writes:
- results/param_sweep/<tag>_outlines.png
- results/param_sweep/<tag>_masks.png
- results/param_sweep/summary.csv
"""
from __future__ import annotations
import csv
import time
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from cellpose import models

SRC = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected/Data/20260423WH/image_20260423_121345_0029.bmp")
OUT = Path(r"D:/Documents/[仕事] 研究データ/Wound Healing/nucleus_trace/analysis_drift_corrected/results/param_sweep")
OUT.mkdir(parents=True, exist_ok=True)


def preprocess(img: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return img
    if mode == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
        return clahe.apply(img)
    if mode == "gamma":
        # gamma < 1 brightens shadows
        norm = img.astype(np.float32) / 255.0
        out = np.power(norm, 0.5) * 255.0
        return out.clip(0, 255).astype(np.uint8)
    if mode == "clahe+gamma":
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
        x = clahe.apply(img)
        norm = x.astype(np.float32) / 255.0
        out = np.power(norm, 0.7) * 255.0
        return out.clip(0, 255).astype(np.uint8)
    raise ValueError(mode)


def outline_image(img: np.ndarray, masks: np.ndarray) -> np.ndarray:
    m = masks
    boundary = np.zeros_like(m, dtype=bool)
    boundary[:-1, :] |= m[:-1, :] != m[1:, :]
    boundary[1:, :] |= m[:-1, :] != m[1:, :]
    boundary[:, :-1] |= m[:, :-1] != m[:, 1:]
    boundary[:, 1:] |= m[:, :-1] != m[:, 1:]
    boundary &= m > 0
    rgb = np.stack([img, img, img], axis=-1)
    rgb[boundary] = [255, 50, 50]
    return rgb


def color_overlay(masks: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(0)
    n = int(masks.max())
    colors = rng.integers(40, 256, size=(n + 1, 3), dtype=np.uint8)
    colors[0] = 0
    return colors[masks]


def main() -> None:
    raw = np.asarray(Image.open(SRC).convert("L"))
    crop = raw[300:900, 600:1200].copy()
    Image.fromarray(crop).save(OUT / "_input_raw.png")

    print("loading cellpose...")
    t0 = time.time()
    model = models.CellposeModel(gpu=True)
    print(f"  loaded in {time.time()-t0:.1f}s (device={'cuda' if model.gpu else 'cpu'})")

    cases = []
    for pre in ["none", "clahe", "gamma", "clahe+gamma"]:
        for flow_t, prob_t in [(0.4, 0.0), (0.7, -1.0), (1.0, -2.0)]:
            cases.append((pre, flow_t, prob_t))

    rows = []
    for pre, flow_t, prob_t in cases:
        tag = f"{pre}_f{flow_t}_p{prob_t}".replace(".", "")
        img = preprocess(crop, pre)
        Image.fromarray(img).save(OUT / f"_pre_{pre}.png") if pre != "none" else None
        t0 = time.time()
        masks, _, _ = model.eval(img, diameter=30,
                                  flow_threshold=flow_t,
                                  cellprob_threshold=prob_t,
                                  normalize=True)
        dt = time.time() - t0
        n = int(masks.max())
        if n > 0:
            areas = np.bincount(masks.ravel())[1:]
            median_area = int(np.median(areas))
            coverage = (masks > 0).mean() * 100
        else:
            median_area, coverage = 0, 0.0
        print(f"  {tag:40s}  cells={n:4d}  median_area={median_area:4d}  cov={coverage:4.1f}%  ({dt:.1f}s)")
        rows.append({"tag": tag, "preprocess": pre, "flow_t": flow_t, "prob_t": prob_t,
                     "n_cells": n, "median_area": median_area, "coverage_pct": coverage,
                     "elapsed_s": round(dt, 1)})
        # overlay raw with outlines for comparison
        Image.fromarray(outline_image(crop, masks)).save(OUT / f"{tag}_outlines.png")
        Image.fromarray(color_overlay(masks)).save(OUT / f"{tag}_masks.png")

    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nwrote", OUT / "summary.csv")


if __name__ == "__main__":
    main()
