"""
Estimate the illumination (shading) profile of the raw tiles from the tile overlaps, separately per channel and experiment.
In an overlap the same cells are imaged at two positions of the camera field: log(B/A) = f(xB, yB) - f(xA, yA).
f is modelled as a separable quadratic, f = ax*x + bx*x^2 + ay*y + by*y^2 (x, y centred at the tile centre, in units of tile size),
fitted by least squares on 60x60 px blocks of every overlap (cells only: both > 200 counts above background).
Output: shading_<exp>_<ch>.json with the coefficients and the fit residual; S(x, y) = exp(f) normalised to 1 at the centre.
"""
import os, sys, glob, json, numpy as np, tifffile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wh_restitch import fix_hot
TW, TH = 1920, 1080

def overlaps(key, ch):
    d = f'tiles/{key}'
    js = f'{d}/{ch}_stitch_info.json'
    if os.path.exists(js):
        info = json.load(open(js)); files = [f'{d}/{ch}_{f}' for f in info['files']]; pos = info['positions_px']; bg = info['background']
    else:
        rep = json.load(open(glob.glob(f'wh/raw_tiles_stacks/{ "withTHz" if "withTHz" in key else "woTHz"}_{key.split("_")[-1]}_raw_restitch.json')[0]))['channels'][ch]
        files = [f'{d}/{f}' for f in rep['files']]; pos = rep['positions']; bg = None
    tiles = [fix_hot(tifffile.imread(f))[0].astype(np.float64) for f in files]
    if bg is None: bg = float(np.median(np.concatenate([t.ravel()[::50] for t in tiles])))
    rows = []
    for i in range(len(files)):
        for j in range(len(files)):
            if i == j: continue
            ya, xa = pos[i]; yb, xb = pos[j]
            y0, y1 = max(ya, yb) + 30, min(ya, yb) + TH - 30; x0, x1 = max(xa, xb) + 30, min(xa, xb) + TW - 30
            if x1 - x0 < 120 or y1 - y0 < 120: continue
            A = tiles[i][y0 - ya:y1 - ya, x0 - xa:x1 - xa] - bg; B = tiles[j][y0 - yb:y1 - yb, x0 - xb:x1 - xb] - bg
            for by in range(0, y1 - y0 - 60, 60):
                for bx in range(0, x1 - x0 - 60, 60):
                    a = A[by:by + 60, bx:bx + 60]; b = B[by:by + 60, bx:bx + 60]; sel = (a > 200) & (b > 200)
                    if sel.sum() < 800: continue
                    r = np.median(b[sel] / a[sel])
                    cy, cx = y0 + by + 30, x0 + bx + 30
                    rows.append(((cx - xa - TW / 2) / TW, (cy - ya - TH / 2) / TH, (cx - xb - TW / 2) / TW, (cy - yb - TH / 2) / TH, np.log(r)))
    return np.array(rows)

def fit(R):
    xa, ya, xb, yb, lr = R.T
    # y terms are identifiable only when vertical overlaps exist (|yb - ya| large); a single row of tiles -> x terms only
    has_y = (np.abs(yb - ya) > 0.2).sum() > 50
    X = np.column_stack([xb - xa, xb**2 - xa**2, yb - ya, yb**2 - ya**2]) if has_y else np.column_stack([xb - xa, xb**2 - xa**2])
    coef, *_ = np.linalg.lstsq(X, lr, rcond=None)
    res = lr - X @ coef
    if not has_y: coef = np.concatenate([coef, [0.0, 0.0]])
    return coef, float(np.std(lr)), float(np.std(res))

def S(coef, x, y):
    """shading factor at tile coordinates (px), 1 at the tile centre"""
    u = (x - TW / 2) / TW; v = (y - TH / 2) / TH
    return np.exp(coef[0] * u + coef[1] * u**2 + coef[2] * v + coef[3] * v**2)

if __name__ == '__main__':
    out = {}
    for exp in ['0910', '0914', '0919']:
        for ch in ['PH', 'HO']:
            Rs = {k: overlaps(k, ch) for k in sorted(os.path.basename(p) for p in glob.glob(f'tiles/{exp}_*'))}
            R = np.concatenate(list(Rs.values()))
            coef, sd0, sd1 = fit(R)
            per = {k: [round(float(c), 4) for c in fit(v)[0]] for k, v in Rs.items() if len(v) > 50}
            prof_x = [round(float(S(coef, x, TH / 2)), 3) for x in np.linspace(0, TW, 9)]
            prof_y = [round(float(S(coef, TW / 2, y)), 3) for y in np.linspace(0, TH, 5)]
            out[f'{exp}_{ch}'] = dict(coef=[float(c) for c in coef], n_blocks=int(len(R)), sd_logratio_before=round(sd0, 4), sd_residual=round(sd1, 4),
                                     per_set_coef=per, profile_x=prof_x, profile_y=prof_y)
            print(f'{exp} {ch}: n={len(R)} sd(log B/A) {sd0:.3f} -> residual {sd1:.3f}; coef {np.round(coef, 3)}')
            print('   S along x (0..1920):', prof_x); print('   S along y (0..1080):', prof_y)
            for k, v in per.items(): print('   ', k, v)
    json.dump(out, open('wh/shading_fit.json', 'w'), indent=1)
