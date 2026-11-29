"""Filopodia detection on the 60x montages of 0914, 0919 and 1022 with two criteria, sheet = unit (6 vs 6):
  original : ridge threshold = wound-noise median + 5 MAD of the image itself (absolute counts; brighter THz images pass dimmer ridges)
  matched  : every image is brought to the same edge brightness before thresholding. Edge brightness Ie = median background-subtracted
             intensity of the sheet within 0-2 um of the outline. Reference Iref = mean Ie of the two control images of the experiment.
             One threshold per experiment, thr_fixed = mean over the control images of (own threshold x Iref/Ie), is applied to all four
             images in the reference scale. Because the Sato response is proportional to intensity, this equals thresholding the
             unscaled ridge image at thr_fixed x Ie/Iref.
Everything else is the original pipeline (0-15 um band outside the sheet, ridge > 2x local wound mean, skeleton touching the outline,
>= 1 um, tips = skeleton end points away from the outline, a bundle without a free end counts as 1 tip).
Outputs in <out>: filopodia_matched_images.csv (per image, both criteria), filopodia_matched_bins.csv (50-um bins, matched),
filopodia_matched_filopodia.csv (per bundle, matched), filopodia_matched_tests.csv (6 vs 6 tests, both criteria).
Usage: python wh_filo_matched_all.py <out>"""
import os, sys, glob, numpy as np, pandas as pd, tifffile, warnings
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
import statsmodels.formula.api as smf
sys.path.insert(0, 'wh'); from wh_filopodia import count_tips; from wh_polarity import canonical_name
warnings.filterwarnings('ignore')
PX = 0.275 * 20 / 60; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
SRC = {'20260914': 'x60_mosaics/0914', '20260919': 'x60_mosaics/0919', '20261022': 'wh6/x60_raw'}

def prep(path):
    name = os.path.basename(path)[:-4]; _, cond, side = canonical_name(name)
    A = tifffile.imread(path).astype(np.float32); valid = morphology.binary_erosion(A > 0, morphology.disk(6))
    As = filters.gaussian(A, 4, preserve_range=True); thr = np.exp(filters.threshold_otsu(np.log1p(As[valid])))
    sheet = (As > thr) & valid; sheet = morphology.remove_small_objects(sheet, 20000); sheet = morphology.remove_small_holes(sheet, 5000)
    bg_all = measure.label((~sheet) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; wound = bg_all == sizes.argmax()
    bgval = float(np.median(A[wound])); B = np.clip(A - bgval, 0, None)
    edge = morphology.dilation(wound, morphology.disk(2)) & sheet
    din = ndi.distance_transform_edt(sheet).astype(np.float32) * PX; Ie = float(np.median(B[sheet & (din <= 2)])); del din, As, A
    band_px = int(round(15 / PX)); dsheet = ndi.distance_transform_edt(~sheet).astype(np.float32); band = wound & (dsheet <= band_px) & (dsheet > 2)
    ridge = filters.sato(filters.gaussian(B, 1.0, preserve_range=True), sigmas=[1.5, 2.5], black_ridges=False)
    far = wound & (dsheet > band_px + 60); noise_r = ridge[far] if far.sum() > 5000 else ridge[wound]
    thr_own = float(np.median(noise_r) + 5 * 1.4826 * np.median(np.abs(noise_r - np.median(noise_r))))
    Wm = wound.astype(np.float32); loc = ndi.uniform_filter(ridge * Wm, 61) / np.maximum(ndi.uniform_filter(Wm, 61), 1e-6)
    print(name, 'Ie', round(Ie), 'thr_own', round(thr_own, 2), flush=True)
    return dict(name=name, cond=cond, side=side, B=B, sheet=sheet, wound=wound, edge=edge, band=band, ridge=ridge, loc=loc, dsheet=dsheet, Ie=Ie, thr_own=thr_own, bg=bgval)

def detect(d, thr_r, tag, exp, want_tables):
    fil = morphology.remove_small_objects((d['ridge'] > thr_r) & (d['ridge'] > 2.0 * d['loc']) & d['band'], 10); sk = morphology.skeletonize(fil)
    lab = measure.label(sk, connectivity=2); rim = (d['dsheet'] <= 4) & ~d['sheet']; touching = np.unique(lab[rim & sk]); cnt = np.bincount(lab.ravel())
    keep = np.zeros(lab.max() + 1, bool); keep[touching] = True; keep &= cnt >= int(round(1.0 / PX)); keep[0] = False
    fsk = keep[lab]; flab = measure.label(fsk, connectivity=2); props = measure.regionprops(flab)
    tips = count_tips(fsk, rim); tips_per = np.bincount(flab[tips], minlength=flab.max() + 1)
    ey, ex = np.where(d['edge']); bins = np.floor(ex * PX / 50.0).astype(int); edge_len = {b: float((bins == b).sum() * PX) for b in np.unique(bins)}
    _, idx = ndi.distance_transform_edt(~d['edge'], return_indices=True)
    rows = []
    for p in props:
        y, x = p.coords[:, 0], p.coords[:, 1]; nx = idx[1][y[0], x[0]]; nt = int(max(1, tips_per[p.label]))
        rows.append(dict(experiment=exp, image=d['name'], condition=d['cond'], side=d['side'], criterion=tag, label=p.label, length_um=float(p.area * PX), n_tips=nt, length_per_tip_um=float(p.area * PX / nt),
                         bin=int(np.floor(nx * PX / 50.0)), mean_intensity=float(d['B'][y, x].mean()), mean_ridge=float(d['ridge'][y, x].mean())))
    fdf = pd.DataFrame(rows); brows = []
    for b, L in edge_len.items():
        if L < 20: continue
        sub = fdf[fdf.bin == b] if len(fdf) else fdf; n = int(len(sub)); nt = int(sub.n_tips.sum()) if n else 0
        brows.append(dict(experiment=exp, image=d['name'], condition=d['cond'], side=d['side'], criterion=tag, bin=b, edge_len_um=L, n_components=n, n_tips=nt, per_100um=nt / L * 100, components_per_100um=n / L * 100))
    L = float(d['edge'].sum() * PX); NT = int(fdf.n_tips.sum()) if len(fdf) else 0
    summ = dict(experiment=exp, image=d['name'], condition=d['cond'], side=d['side'], criterion=tag, thr_used=thr_r, edge_um=L, n_tips=NT, n_components=len(props), tips_per_100um=NT / L * 100,
                components_per_100um=len(props) / L * 100, len_med_um=float(fdf.length_per_tip_um.median()) if len(fdf) else np.nan, filo_intensity_med=float(fdf.mean_intensity.median()) if len(fdf) else np.nan)
    return summ, fdf, pd.DataFrame(brows)

IM, BN, FL = [], [], []
def run_one(d, thr_fixed, Iref, exp):
    s1, f1, b1 = detect(d, d['thr_own'], 'original', exp, True)
    s2, f2, b2 = detect(d, thr_fixed * d['Ie'] / Iref, 'matched', exp, True)
    for s in (s1, s2): s.update(edge_brightness=d['Ie'], Iref=Iref, thr_own=d['thr_own'], thr_fixed_ref=thr_fixed, background=d['bg'])
    IM.extend([s1, s2]); BN.extend([b1, b2]); FL.extend([f1, f2])
    print(exp, d['name'], 'orig %.2f  matched %.2f /100um' % (s1['tips_per_100um'], s2['tips_per_100um']), flush=True)
    pd.DataFrame(IM).to_csv(os.path.join(out, 'filopodia_matched_images.csv'), index=False, float_format='%.5g')
for exp, src in SRC.items():
    paths = [p for p in sorted(glob.glob(os.path.join(src, '*_60x.tif'))) if 'Jasp' not in os.path.basename(p)]
    cpaths = [p for p in paths if canonical_name(os.path.basename(p)[:-4])[1] == 'woTHz']; tpaths = [p for p in paths if p not in cpaths]
    # controls: hold at most two images in memory
    c1 = prep(cpaths[0]); c2 = prep(cpaths[1]); Iref = (c1['Ie'] + c2['Ie']) / 2; thr_fixed = float(np.mean([c1['thr_own'] * Iref / c1['Ie'], c2['thr_own'] * Iref / c2['Ie']]))
    run_one(c2, thr_fixed, Iref, exp); del c2; run_one(c1, thr_fixed, Iref, exp); del c1
    for p in tpaths:
        d = prep(p); run_one(d, thr_fixed, Iref, exp); del d
I = pd.DataFrame(IM); I.to_csv(os.path.join(out, 'filopodia_matched_images.csv'), index=False, float_format='%.5g')
pd.concat(BN).to_csv(os.path.join(out, 'filopodia_matched_bins.csv'), index=False, float_format='%.5g')
pd.concat(FL).to_csv(os.path.join(out, 'filopodia_matched_filopodia.csv'), index=False, float_format='%.5g')
rows = []
for tag in ['original', 'matched']:
    for m, kind in [('tips_per_100um', 'ratio'), ('components_per_100um', 'ratio'), ('len_med_um', 'ratio'), ('filo_intensity_med', 'ratio')]:
        t = I[I.criterion == tag].copy(); t['thz'] = (t.condition == 'withTHz').astype(int); t['y'] = np.log(t[m]); r = smf.ols('y ~ C(experiment) + thz', t).fit()
        e = t.groupby(['experiment', 'thz']).y.mean().unstack(); de = e[1] - e[0]; cm = t[t.thz == 0].groupby('experiment').y.mean()
        above = int((t[t.thz == 1].y.values > t[t.thz == 1].experiment.map(cm).values).sum())
        rows.append(dict(criterion=tag, metric=m, ctrl_mean_of_sheets=np.exp(t[t.thz == 0].y.mean()), thz_mean_of_sheets=np.exp(t[t.thz == 1].y.mean()), ratio_THz=np.exp(r.params['thz']),
                         ci_lo=np.exp(r.conf_int().loc['thz'][0]), ci_hi=np.exp(r.conf_int().loc['thz'][1]), p_6v6=r.pvalues['thz'], per_exp=' / '.join(f'{np.exp(v):.3f}' for v in de.values), THz_sheets_above_ctrl=f'{above}/6'))
T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'filopodia_matched_tests.csv'), index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(I[['experiment', 'image', 'condition', 'criterion', 'edge_brightness', 'thr_used', 'tips_per_100um', 'components_per_100um', 'len_med_um']].round(3).to_string()); print(T.round(4).to_string())
