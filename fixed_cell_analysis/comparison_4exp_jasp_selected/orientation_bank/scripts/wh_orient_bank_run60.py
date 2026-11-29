"""60x multi-orientation analysis, memory-light: column chunks; window profiles are stored, metrics computed afterwards.
Windows: WIN x WIN px tiles of the sheet within 0-30 um of the free edge (>= 80 % sheet pixels), grouped into bands 0-2 / 2-10 / 10-30 um
by the distance of the window centre, and into 50-um edge segments by x. Floor = 99th percentile of window maxima in cell-free wound
windows (> 15 um from the sheet). Outputs bank60_windows.csv, bank60_segments.csv, bank60_sheets.csv, bank60_tests.csv.
Usage: python wh_orient_bank_run60.py <out>"""
import os, sys, glob, numpy as np, pandas as pd, tifffile, warnings
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
import statsmodels.formula.api as smf
sys.path.insert(0, 'wh7'); sys.path.insert(0, 'wh')
from wh_orient_bank import responses, peaks
from wh_polarity import canonical_name
warnings.filterwarnings('ignore')
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
NA = 18; ANG = np.arange(NA) * np.pi / NA; PX = 0.275 * 20 / 60; WIN = 24; SA, SL = 1.5, 8.0; CH, OV = 1200, 48
SRC = {'20260914': 'x60_mosaics/0914', '20260919': 'x60_mosaics/0919', '20261022': 'wh6/x60_raw'}; BANDS = [(0, 2), (2, 10), (10, 30)]
wrows, seg_rows = [], []
for exp, src in SRC.items():
    for p in sorted(glob.glob(os.path.join(src, '*_60x.tif'))):
        name = os.path.basename(p)[:-4]; _, cond, side = canonical_name(name)
        if cond not in ('woTHz', 'withTHz'): continue
        A = tifffile.imread(p).astype(np.float32); valid = morphology.binary_erosion(A > 0, morphology.disk(6))
        As = filters.gaussian(A, 4, preserve_range=True); thr = np.exp(filters.threshold_otsu(np.log1p(As[valid]))); sheet = (As > thr) & valid; del As
        sheet = morphology.remove_small_objects(sheet, 20000); sheet = morphology.remove_small_holes(sheet, 5000)
        bg_all = measure.label((~sheet) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; wound = bg_all == sizes.argmax(); del bg_all
        B = np.clip(A - np.median(A[wound]), 0, None); del A
        edge = morphology.dilation(wound, morphology.disk(2)) & sheet; dm = ndi.distance_transform_edt(~edge).astype(np.float32) * PX
        dout = ndi.distance_transform_edt(~sheet).astype(np.float32) * PX
        dw = filters.gaussian(ndi.distance_transform_edt(~wound).astype(np.float32), 20.0, preserve_range=True); beta = np.arctan2(ndi.sobel(dw, axis=1), ndi.sobel(dw, axis=0)); del dw
        tangent = ((beta + np.pi / 2) % np.pi).astype(np.float32); del beta
        H, W = B.shape; profs = []; noise = []
        for x0 in range(0, W, CH):
            a, b = max(0, x0 - OV), min(W, x0 + CH + OV); st, _ = responses(B[:, a:b], SA, SL, NA); st = np.clip(st - st.min(axis=0, keepdims=True), 0, None)
            for y in range(0, H - WIN + 1, WIN):
                for x in range(x0, min(W, x0 + CH) - WIN + 1, WIN):
                    xs = slice(x - a, x - a + WIN); ys = slice(y, y + WIN)
                    if wound[ys, x:x + WIN].all() and dout[y + WIN // 2, x + WIN // 2] > 15:
                        if len(noise) < 6000: noise.append(float(st[:, ys, xs].mean(axis=(1, 2)).max()))
                        continue
                    sm = sheet[ys, x:x + WIN].mean()
                    if sm < 0.8: continue
                    dc = float(dm[y + WIN // 2, x + WIN // 2])
                    if dc >= 30: continue
                    profs.append((x + WIN // 2, y + WIN // 2, dc, float(tangent[y + WIN // 2, x + WIN // 2]), st[:, ys, xs].mean(axis=(1, 2)).astype(np.float32)))
            del st
        floor = float(np.percentile(noise, 99)) if noise else 0.0
        for cx, cy, dc, tg, prof in profs:
            if prof.max() <= floor: continue
            pk = peaks(prof, 0.5, 0.25, floor); band = next(((lo, hi) for lo, hi in BANDS if lo <= dc < hi), None)
            if band is None: continue
            pr = np.roll(prof, -int(round(tg / (np.pi / NA))))
            wrows.append(dict(experiment=exp, image=name, condition=cond, side=side, cx=cx, cy=cy, dist_um=dc, band_lo=band[0], band_hi=band[1], segment=int(cx * PX // 50), n_peaks=len(pk), dominance=float(prof.max() / prof.sum()),
                              **{f'p{i}': float(v) for i, v in enumerate(prof)}, **{f'r{i}': float(v) for i, v in enumerate(pr)}))
        print(exp, name, 'floor', round(floor, 3), 'windows', sum(1 for r in wrows if r['image'] == name and r['experiment'] == exp), flush=True)
        del B, sheet, wound, edge, dm, dout, tangent
        pd.DataFrame(wrows).to_csv(os.path.join(out, 'bank60_windows.csv'), index=False, float_format='%.5g')
Wd = pd.DataFrame(wrows); P = [f'p{i}' for i in range(NA)]; R = [f'r{i}' for i in range(NA)]
def agg(g):
    acc = g[P].sum().values; accr = g[R].sum().values; pa = acc / acc.sum(); pr = accr / accr.sum(); z = np.sum(pa * np.exp(2j * ANG)); zr = np.sum(pr * np.exp(2j * ANG))
    return pd.Series(dict(n_windows=len(g), order=np.abs(z), cos2theta_rows=z.real, order_rel=np.abs(zr), cos2delta=zr.real, entropy=-np.sum(pa[pa > 0] * np.log(pa[pa > 0])) / np.log(NA), crossing=(g.n_peaks >= 2).mean(), dominance=g.dominance.mean()))
SEG = Wd.groupby(['experiment', 'image', 'condition', 'side', 'band_lo', 'band_hi', 'segment']).apply(agg).reset_index(); SEG = SEG[SEG.n_windows >= 3]
SEG.to_csv(os.path.join(out, 'bank60_segments.csv'), index=False, float_format='%.5g')
S = SEG.groupby(['experiment', 'image', 'condition', 'side', 'band_lo', 'band_hi']).apply(lambda g: pd.Series({m: np.average(g[m], weights=g.n_windows) for m in ['order', 'order_rel', 'cos2delta', 'entropy', 'crossing', 'dominance']} | {'n_windows': g.n_windows.sum()})).reset_index()
S.to_csv(os.path.join(out, 'bank60_sheets.csv'), index=False, float_format='%.5g'); trows = []
for (lo, hi), g in S.groupby(['band_lo', 'band_hi']):
    for m in ['order', 'order_rel', 'cos2delta', 'entropy', 'crossing', 'dominance']:
        t = g.copy(); t['thz'] = (t.condition == 'withTHz').astype(int); r = smf.ols(f'{m} ~ C(experiment) + thz', t).fit()
        e = t.groupby(['experiment', 'thz'])[m].mean().unstack(); de = e[1] - e[0]; cm_ = t[t.thz == 0].groupby('experiment')[m].mean(); above = int((t[t.thz == 1][m].values > t[t.thz == 1].experiment.map(cm_).values).sum())
        trows.append(dict(band_um=f'{lo}-{hi}', metric=m, ctrl=t[t.thz == 0][m].mean(), thz=t[t.thz == 1][m].mean(), diff_THz=r.params['thz'], ci_lo=r.conf_int().loc['thz'][0], ci_hi=r.conf_int().loc['thz'][1], p_6v6=r.pvalues['thz'], per_exp=' / '.join(f'{v:+.3f}' for v in de.values), THz_sheets_above_ctrl=f'{above}/6'))
T = pd.DataFrame(trows); T.to_csv(os.path.join(out, 'bank60_tests.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(T.round(4).to_string())
