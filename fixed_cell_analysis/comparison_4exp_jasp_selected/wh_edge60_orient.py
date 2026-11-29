"""60x: threshold-free orientation and contrast measures per distance band from the free edge, sheet = unit (6 vs 6).
Per image: sheet mask (Otsu on smoothed log intensity, as in the filopodia analysis), wound = largest cell-free region, free edge =
sheet pixels touching the wound; distance d from the free edge inside the sheet. Structure tensor on log1p(background-subtracted
intensity) (gradient sigma 2 px, integration sigma 6 px, as in wh_edgeprofile.py): local orientation psi and coherency (0 = isotropic,
1 = perfectly parallel locally). Per band (0-2, 2-10, 10-30 um) and sheet:
  coherency_mean  : mean coherency over all band pixels (no skeleton, no threshold)
  order           : |< coherency x exp(2 i psi) >| / <coherency> over the band, i.e. how parallel the local orientations are to ONE
                    common axis across the whole band (1 = all parallel). Computed per 50-um edge segment and averaged (edge curvature
                    would otherwise lower it), and also over the whole band.
  cos2delta       : mean cos 2(psi - edge tangent) weighted by coherency (+1 parallel to the edge)
  p90_p50, cv     : fibre contrast of the band's pixel intensities (threshold-free)
Usage: python wh_edge60_orient.py <out>"""
import os, sys, glob, numpy as np, pandas as pd, tifffile, warnings
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
import statsmodels.formula.api as smf
sys.path.insert(0, 'wh'); from wh_polarity import canonical_name
warnings.filterwarnings('ignore')
PX = 0.275 * 20 / 60; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
BP_LO, BP_HI, S_INT = float(os.environ.get('BP_LO', 0)), float(os.environ.get('BP_HI', 0)), float(os.environ.get('S_INT', 6.0))   # band-pass sigmas (px; 0 = original log1p + gradient sigma 2) and integration sigma (px)
SRC = {'20260914': 'x60_mosaics/0914', '20260919': 'x60_mosaics/0919', '20261022': 'wh6/x60_raw'}
BANDS = [(0, 2), (2, 10), (10, 30)]
rows = []
for exp, src in SRC.items():
    for p in sorted(glob.glob(os.path.join(src, '*_60x.tif'))):
        name = os.path.basename(p)[:-4]; _, cond, side = canonical_name(name)
        if cond not in ('woTHz', 'withTHz'): continue
        A = tifffile.imread(p).astype(np.float32); valid = morphology.binary_erosion(A > 0, morphology.disk(6))
        As = filters.gaussian(A, 4, preserve_range=True); thr = np.exp(filters.threshold_otsu(np.log1p(As[valid]))); del As
        sheet = (filters.gaussian(A, 4, preserve_range=True) > thr) & valid
        sheet = morphology.remove_small_objects(sheet, 20000); sheet = morphology.remove_small_holes(sheet, 5000)
        bg_all = measure.label((~sheet) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; wound = bg_all == sizes.argmax(); del bg_all
        bgval = float(np.median(A[wound])); B = np.clip(A - bgval, 0, None); del A
        edge = morphology.dilation(wound, morphology.disk(2)) & sheet
        dm = ndi.distance_transform_edt(~edge).astype(np.float32) * PX
        # structure tensor
        if BP_LO > 0: Is = filters.gaussian(B, BP_LO, preserve_range=True) - filters.gaussian(B, BP_HI, preserve_range=True)   # band-pass: keeps fibre-scale structure, removes slow gradients
        else: Is = filters.gaussian(np.log1p(B), 2.0, preserve_range=True)
        Iy = ndi.sobel(Is, axis=0); Ix = ndi.sobel(Is, axis=1); del Is
        Jyy = filters.gaussian(Iy * Iy, S_INT); Jxx = filters.gaussian(Ix * Ix, S_INT); Jyx = filters.gaussian(Iy * Ix, S_INT); del Iy, Ix
        psi = 0.5 * np.arctan2(2 * Jyx, Jyy - Jxx); coh = (np.sqrt((Jyy - Jxx) ** 2 + 4 * Jyx ** 2) / (Jyy + Jxx + 1e-12)).astype(np.float32); del Jyy, Jxx, Jyx
        # edge normal from the smoothed distance-to-wound map
        dw = filters.gaussian(ndi.distance_transform_edt(~wound).astype(np.float32), 20.0, preserve_range=True); gy = ndi.sobel(dw, axis=0); gx = ndi.sobel(dw, axis=1); beta = np.arctan2(gx, gy); del dw, gy, gx
        dlt = (psi - beta + np.pi / 2) % np.pi - np.pi / 2; cos2d = np.cos(2 * dlt).astype(np.float32); del dlt, beta
        e2 = np.exp(2j * psi).astype(np.complex64); del psi
        ey, ex = np.where(edge); segs = np.unique(np.floor(ex * PX / 50).astype(int))
        for lo, hi in BANDS:
            band = sheet & (dm >= lo) & (dm < hi)
            if band.sum() < 1000: continue
            w = coh[band]; v = B[band]
            order_whole = float(np.abs((w * e2[band]).sum()) / w.sum())
            orders, areas = [], []
            for s_ in segs:
                x0, x1 = int(s_ * 50 / PX), int((s_ + 1) * 50 / PX); bs = band[:, x0:x1]
                if bs.sum() < 2000: continue
                ws = coh[:, x0:x1][bs]; orders.append(float(np.abs((ws * e2[:, x0:x1][bs]).sum()) / ws.sum())); areas.append(bs.sum())
            rows.append(dict(experiment=exp, image=name, condition=cond, side=side, band_lo=lo, band_hi=hi, area_um2=float(band.sum() * PX ** 2), n_segments=len(orders),
                             coherency_mean=float(w.mean()), order_segments=float(np.average(orders, weights=areas)) if orders else np.nan, order_whole=order_whole,
                             cos2delta=float((w * cos2d[band]).sum() / w.sum()), p90_p50=float(np.percentile(v, 90) / np.percentile(v, 50)), cv=float(v.std() / v.mean()), intensity_mean=float(v.mean())))
        print(exp, name, ' | '.join(f'{r["band_lo"]}-{r["band_hi"]}: coh {r["coherency_mean"]:.3f} ord {r["order_segments"]:.3f} cos2d {r["cos2delta"]:.3f} p90/p50 {r["p90_p50"]:.2f}' for r in rows[-3:]), flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, 'edge60_orient_sheets.csv'), index=False, float_format='%.5g')
        del B, sheet, wound, edge, dm, coh, cos2d, e2, band, valid
R = pd.DataFrame(rows); trows = []
for (lo, hi), g in R.groupby(['band_lo', 'band_hi']):
    for m in ['coherency_mean', 'order_segments', 'order_whole', 'cos2delta', 'p90_p50', 'cv', 'intensity_mean']:
        t = g.copy(); t['thz'] = (t.condition == 'withTHz').astype(int); kind = 'ratio' if m in ('p90_p50', 'cv', 'intensity_mean') else 'diff'; t['y'] = np.log(t[m]) if kind == 'ratio' else t[m]
        r = smf.ols('y ~ C(experiment) + thz', t).fit(); f = np.exp if kind == 'ratio' else (lambda x: x)
        e = t.groupby(['experiment', 'thz']).y.mean().unstack(); de = e[1] - e[0]; cm_ = t[t.thz == 0].groupby('experiment').y.mean(); above = int((t[t.thz == 1].y.values > t[t.thz == 1].experiment.map(cm_).values).sum())
        trows.append(dict(band_um=f'{lo}-{hi}', metric=m, kind=kind, ctrl=f(t[t.thz == 0].y.mean()), thz=f(t[t.thz == 1].y.mean()), effect=f(r.params['thz']), ci_lo=f(r.conf_int().loc['thz'][0]), ci_hi=f(r.conf_int().loc['thz'][1]), p_6v6=r.pvalues['thz'],
                          per_exp=' / '.join(f'{f(v):.3f}' for v in de.values), THz_sheets_above_ctrl=f'{above}/6'))
T = pd.DataFrame(trows); T.to_csv(os.path.join(out, 'edge60_orient_tests.csv'), index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(T.round(4).to_string())
