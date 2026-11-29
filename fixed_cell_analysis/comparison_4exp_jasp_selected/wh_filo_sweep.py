"""Threshold sweep for the filopodia count: for each 60x montage, detect with ridge threshold = k x (own noise threshold), k = 0.4 ... 3,
everything else unchanged (0-15 um band, > 2x local wound mean, skeleton touching the outline, >= 1 um, tip count).
If THz truly has more filopodia, the THz/control ratio stays > 1 as k decreases and both curves saturate; if THz filopodia are only
brighter, the ratio falls toward 1 as k decreases. Usage: python wh_filo_sweep.py <out>"""
import os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, 'wh7'); sys.path.insert(0, 'wh')
from wh_filo_matched_all import prep, detect, SRC, canonical_name
out = sys.argv[1]; os.makedirs(out, exist_ok=True); KS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0]
rows = []
for exp, src in SRC.items():
    for p in sorted(glob.glob(os.path.join(src, '*_60x.tif'))):
        if 'Jasp' in os.path.basename(p): continue
        d = prep(p)
        for k in KS:
            s, f, b = detect(d, k * d['thr_own'], f'k={k}', exp, False); s['k'] = k; rows.append(s)
        print(exp, d['name'], ' '.join(f'{k}:{r["tips_per_100um"]:.1f}' for k, r in zip(KS, rows[-len(KS):])), flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, 'filopodia_threshold_sweep.csv'), index=False, float_format='%.5g'); del d
