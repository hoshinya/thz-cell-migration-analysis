"""SNR sensitivity test of the 60x line-bank orientation metrics.
1) Estimate the pixel-noise model of a 60x raw mosaic: var = a + mean/g from the lower envelope of local variance (7x7 patches,
   residual from a plane fit) vs local mean inside the sheet.
2) Add Gaussian noise to the image so that the SNR falls by a factor f (f = 1.18 ~ shot-noise-limited 1.4x signal; f = 1.4 ~
   read-noise-limited), recompute order / crossing per band with the same pipeline, and compare with the THz - control differences.
Usage: python wh_bank60_noise.py <image.tif> <out_prefix> [f1 f2 ...]"""
import os, sys, numpy as np, pandas as pd, tifffile, warnings
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
sys.path.insert(0, 'wh7'); from wh_orient_bank import responses, peaks
warnings.filterwarnings('ignore')
NA = 18; ANG = np.arange(NA) * np.pi / NA; PX = 0.275 * 20 / 60; WIN = 24; SA, SL = 1.5, 8.0; CH, OV = 1200, 48; BANDS = [(0, 2), (2, 10), (10, 30)]

def segment(A):
    valid = morphology.binary_erosion(A > 0, morphology.disk(6)); As = filters.gaussian(A, 4, preserve_range=True)
    thr = np.exp(filters.threshold_otsu(np.log1p(As[valid]))); sheet = (As > thr) & valid
    sheet = morphology.remove_small_objects(sheet, 20000); sheet = morphology.remove_small_holes(sheet, 5000)
    bg = measure.label((~sheet) & valid); sizes = np.bincount(bg.ravel()); sizes[0] = 0; wound = bg == sizes.argmax()
    return sheet, wound

def noise_model(A, sheet, wound, n=200000, seed=0):
    """lower-envelope estimate of noise variance vs mean: returns (a, g, table)"""
    rng = np.random.default_rng(seed); H, W = A.shape; k = 3
    ys = rng.integers(k, H - k, n); xs = rng.integers(k, W - k, n); ok = sheet[ys, xs] | wound[ys, xs]; ys, xs = ys[ok], xs[ok]
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]; X = np.stack([np.ones(49), yy.ravel(), xx.ravel()], 1); Pm = X @ np.linalg.pinv(X)   # projection onto plane
    means, vars_ = [], []
    for y, x in zip(ys, xs):
        p = A[y - k:y + k + 1, x - k:x + k + 1].ravel(); r = p - Pm @ p; means.append(p.mean()); vars_.append((r ** 2).sum() / (49 - 3))
    means, vars_ = np.array(means), np.array(vars_); tab = []
    for lo, hi in zip(np.percentile(means, np.arange(0, 100, 5)), np.percentile(means, np.arange(5, 105, 5))):
        m = (means >= lo) & (means < hi)
        if m.sum() > 200: tab.append((means[m].mean(), np.percentile(vars_[m], 10)))
    tab = np.array(tab); c = np.polyfit(tab[:, 0], tab[:, 1], 1); return c[1], 1 / c[0], tab

def metrics(A, sheet, wound):
    B = np.clip(A - np.median(A[wound]), 0, None); edge = morphology.dilation(wound, morphology.disk(2)) & sheet
    dm = ndi.distance_transform_edt(~edge).astype(np.float32) * PX; dout = ndi.distance_transform_edt(~sheet).astype(np.float32) * PX
    H, W = B.shape; profs, noise = [], []
    for x0 in range(0, W, CH):
        a, b = max(0, x0 - OV), min(W, x0 + CH + OV); st, _ = responses(B[:, a:b], SA, SL, NA); st = np.clip(st - st.min(axis=0, keepdims=True), 0, None)
        for y in range(0, H - WIN + 1, WIN):
            for x in range(x0, min(W, x0 + CH) - WIN + 1, WIN):
                xs = slice(x - a, x - a + WIN); ys = slice(y, y + WIN)
                if wound[ys, x:x + WIN].all() and dout[y + WIN // 2, x + WIN // 2] > 15:
                    if len(noise) < 6000: noise.append(float(st[:, ys, xs].mean(axis=(1, 2)).max()))
                    continue
                if sheet[ys, x:x + WIN].mean() < 0.8: continue
                dc = float(dm[y + WIN // 2, x + WIN // 2])
                if dc >= 30: continue
                profs.append((dc, st[:, ys, xs].mean(axis=(1, 2)).astype(np.float32)))
        del st
    floor = float(np.percentile(noise, 99)); rows = []
    for lo, hi in BANDS:
        sel = [p for d, p in profs if lo <= d < hi and p.max() > floor]
        if not sel: continue
        acc = np.sum(sel, axis=0); pa = acc / acc.sum(); z = np.sum(pa * np.exp(2j * ANG)); npk = np.array([len(peaks(p, 0.5, 0.25, floor)) for p in sel])
        rows.append(dict(band=f'{lo}-{hi}', n_windows=len(sel), floor=floor, order=abs(z), crossing=(npk >= 2).mean(), dominance=np.mean([p.max() / p.sum() for p in sel]), pmax_med=np.median([p.max() for p in sel])))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    path, pref = sys.argv[1], sys.argv[2]; facs = [float(f) for f in sys.argv[3:]] or [1.18, 1.4]
    A = tifffile.imread(path).astype(np.float32); sheet, wound = segment(A); a, g, tab = noise_model(A, sheet, wound)
    print(f'{os.path.basename(path)}: noise model var = {a:.1f} + mean/{g:.2f}; sheet mean {A[sheet].mean():.0f}, wound mean {A[wound].mean():.0f}', flush=True)
    pd.DataFrame(tab, columns=['mean', 'var_p10']).to_csv(pref + '_noise_model.csv', index=False)
    out = [metrics(A, sheet, wound).assign(snr_factor=1.0)]; print(out[0].round(4).to_string(), flush=True); rng = np.random.default_rng(1)
    for f in facs:
        v0 = a + np.clip(A, 0, None) / g; add = np.sqrt(np.clip(v0 * (f ** 2 - 1), 0, None)).astype(np.float32)   # SNR / f  <=>  var x f^2
        An = (A + rng.standard_normal(A.shape).astype(np.float32) * add); An[A <= 0] = 0
        m = metrics(An, sheet, wound).assign(snr_factor=f); print(m.round(4).to_string(), flush=True); out.append(m); del An, add
    pd.concat(out).to_csv(pref + '_snr_test.csv', index=False, float_format='%.5g')
