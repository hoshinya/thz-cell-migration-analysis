"""Mean background-subtracted F-actin intensity of each 24-px window used in bank60 (same grid), for brightness-matched checks.
Usage: python wh_bank60_winint.py <out>  -> <out>/bank60_window_intensity.csv (experiment, image, cx, cy, imean, sheet_median)"""
import os, sys, glob, numpy as np, pandas as pd, tifffile, warnings
sys.path.insert(0, 'wh7'); sys.path.insert(0, 'wh'); from wh_bank60_noise import segment; from wh_polarity import canonical_name
warnings.filterwarnings('ignore'); out = sys.argv[1]; WIN = 24
SRC = {'20260914': 'x60_mosaics/0914', '20260919': 'x60_mosaics/0919', '20261022': 'wh6/x60_raw'}; rows = []
for exp, src in SRC.items():
    for p in sorted(glob.glob(os.path.join(src, '*_60x.tif'))):
        name = os.path.basename(p)[:-4]; _, cond, side = canonical_name(name)
        if cond not in ('woTHz', 'withTHz'): continue
        A = tifffile.imread(p).astype(np.float32); sheet, wound = segment(A); B = np.clip(A - np.median(A[wound]), 0, None); med = float(np.median(B[sheet]))
        H, W = B.shape; Hc, Wc = H // WIN, W // WIN
        bm = B[:Hc * WIN, :Wc * WIN].reshape(Hc, WIN, Wc, WIN).mean(axis=(1, 3)); sm = sheet[:Hc * WIN, :Wc * WIN].reshape(Hc, WIN, Wc, WIN).mean(axis=(1, 3))
        ys, xs = np.nonzero(sm >= 0.8)
        rows += [dict(experiment=exp, image=name, cx=int(x * WIN + WIN // 2), cy=int(y * WIN + WIN // 2), imean=float(bm[y, x]), sheet_median=med) for y, x in zip(ys, xs)]
        print(exp, name, len(ys), round(med, 1), flush=True); del A, B, sheet, wound
pd.DataFrame(rows).to_csv(os.path.join(out, 'bank60_window_intensity.csv'), index=False, float_format='%.5g')
