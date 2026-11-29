"""Multi-orientation (line-filter-bank) fibre analysis, 20x selected cells and 60x edge bands. Sheet = unit.
Per pixel: responses of 18 elongated line detectors (0-170 deg); the isotropic part (min over angles) is removed so that blobs and
smooth gradients do not contribute. Windows (W_WIN px) tile the cell / band; a window is used if >= 80 % of it is inside the mask.
Window profile = mean response over the window and angles -> peaks (local maxima >= 50 % of max separated by a dip >= 25 % of max,
and max above the wound-noise floor = 99th percentile of window maxima in a cell-free wound patch of the same image).
Per cell (20x) / per 50-um segment and band (60x), from the windows:
  order      : |sum P(theta) exp(2 i theta)| of the accumulated orientation distribution (0 random .. 1 all parallel)
  cos2theta  : direction of that distribution relative to the migration axis (20x) or the local edge tangent (60x: cos2delta, +1 parallel to edge)
  entropy    : normalised Shannon entropy of the distribution (1 uniform .. 0 single angle)
  crossing   : fraction of windows with >= 2 prominent orientation peaks (crossing / overlapping fibres)
  dominance  : mean over windows of (max response / sum over angles) (how much one direction dominates locally)
Usage: python wh_orient_bank_run.py 20x <out> | 60x <out>"""
import os, sys, glob, numpy as np, pandas as pd, tifffile, warnings
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
import statsmodels.formula.api as smf
sys.path.insert(0, 'wh7'); sys.path.insert(0, 'wh')
from wh_orient_bank import responses, peaks
from wh_polarity import canonical_name
warnings.filterwarnings('ignore')
mode, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
NA = 18; ANG = np.arange(NA) * np.pi / NA

def bank(img, s_across, s_along, chunk=1500, ov=48):
    """responses in column chunks; isotropic part removed"""
    H, W = img.shape; st = np.zeros((NA, H, W), np.float32)
    for x0 in range(0, W, chunk):
        a, b = max(0, x0 - ov), min(W, x0 + chunk + ov); r, _ = responses(img[:, a:b], s_across, s_along, NA); r -= r.min(axis=0, keepdims=True)
        st[:, :, x0:min(W, x0 + chunk)] = r[:, :, x0 - a:x0 - a + min(W, x0 + chunk) - x0]
    return np.clip(st, 0, None)

def noise_floor(st, wound, win):
    """99th percentile of window-max over cell-free wound windows"""
    H, W = wound.shape; vals = []
    for y in range(0, H - win, win * 2):
        for x in range(0, W - win, win * 2):
            if wound[y:y + win, x:x + win].all(): vals.append(st[:, y:y + win, x:x + win].mean(axis=(1, 2)).max())
            if len(vals) > 4000: break
    return float(np.percentile(vals, 99)) if vals else 0.0

def region_metrics(st, mask, win, floor, rot=None):
    """windows tiling the bounding box of mask; rot: per-window rotation (angle index) to express directions relative to a local axis"""
    ys, xs = np.where(mask)
    if len(ys) == 0: return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    acc = np.zeros(NA); acc_rel = np.zeros(NA); n_used = n_cross = 0; dom = []
    for y in range(y0, y1 - win + 1, win):
        for x in range(x0, x1 - win + 1, win):
            m = mask[y:y + win, x:x + win]
            if m.mean() < 0.8: continue
            prof = st[:, y:y + win, x:x + win].mean(axis=(1, 2))
            if prof.max() <= floor: continue
            pk = peaks(prof, 0.5, 0.25, floor); n_used += 1; n_cross += len(pk) >= 2; dom.append(prof.max() / prof.sum())
            acc += prof
            if rot is not None: acc_rel += np.roll(prof, -int(round(rot[y + win // 2, x + win // 2] / (np.pi / NA))))
    if n_used < 3: return None
    p = acc / acc.sum(); z = np.sum(p * np.exp(2j * ANG)); ent = -np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(NA)
    d = dict(n_windows=n_used, order=float(np.abs(z)), cos2theta=float(z.real), entropy=float(ent), crossing=n_cross / n_used, dominance=float(np.mean(dom)))
    if rot is not None: pr = acc_rel / acc_rel.sum(); zr = np.sum(pr * np.exp(2j * ANG)); d['cos2delta'] = float(zr.real); d['order_rel'] = float(np.abs(zr))
    return d

rows = []
if mode == '20x':
    sys.path.insert(0, 'wh7'); from wh_cortex_contrast20 import SETS, SEL
    PX = 0.275; WIN = 12; SA, SL = 1.0, 3.0            # fibre half-width ~0.3 um, detector length ~1.6 um
    for exp, img, src, tidf, mstem, pdir, srcname in ([] if '--stats' in sys.argv else SETS):
        if src[0] == 'stack': a = tifffile.imread(src[1]); PH = a[1].astype(np.float32); del a
        else: PH = tifffile.imread(src[2]).astype(np.float32)
        tid = tifffile.imread(tidf); tidP = tid[1] if tid.ndim == 3 else tid
        cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32); nuc = tifffile.imread(mstem + '_cp_nuclei.tif').astype(np.int32)
        H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1]); PH, cell, nuc, tidP = PH[:H, :W], cell[:H, :W], nuc[:H, :W], tidP[:H, :W]
        cm = pd.read_csv(f'{pdir}/cell_measurements.csv'); cm = cm[cm.source_file == srcname]; cname = cm.image.iloc[0]
        tb = pd.read_csv(f'{pdir}/{cname}_tile_backgrounds.csv'); tb = tb[tb.channel == 'actin']
        bg = np.full((H, W), cm.background_actin.iloc[0], np.float32)
        for _, r in tb.iterrows(): bg[tidP == r.tile] = r.background
        A = np.clip(PH - bg, 0, None); valid = PH > 0
        fg = (cell > 0) | (filters.gaussian(A, 3, preserve_range=True) > np.percentile(A[cell > 0], 10))
        lab_ = measure.label(~fg & valid); sz = np.bincount(lab_.ravel()); sz[0] = 0; wound = lab_ == sz.argmax()
        st = bank(A, SA, SL); floor = noise_floor(st, wound, WIN)
        sel = SEL[(SEL.experiment == exp) & (SEL.image == cname)]; objs = ndi.find_objects(cell)
        for _, s in sel.iterrows():
            lab = int(s.label); sl = objs[lab - 1]
            if sl is None: continue
            m = (cell[sl] == lab) & ~morphology.dilation(nuc[sl] == lab, morphology.disk(2))
            d = region_metrics(st[:, sl[0], sl[1]], m, WIN, floor)
            if d is None: continue
            rows.append(dict(experiment=exp, image=cname, condition=s.condition, side=s.side, group=s.group, label=lab, floor=floor, **d))
        print(exp, cname, 'floor', round(floor, 3), len(sel), flush=True); del st, A, PH
    CC = pd.DataFrame(rows) if rows else pd.read_csv(os.path.join(out, 'bank20_cells.csv'), dtype={'experiment': str}); CC.to_csv(os.path.join(out, 'bank20_cells.csv'), index=False, float_format='%.5g')
    trows = []
    for g in ['edge', 'follower']:
        S = CC[CC.group == g].groupby(['experiment', 'condition', 'side']).agg(order=('order', 'mean'), cos2theta=('cos2theta', 'mean'), entropy=('entropy', 'mean'), crossing=('crossing', 'mean'), dominance=('dominance', 'mean'), n=('label', 'size')).reset_index(); S['thz'] = (S.condition == 'withTHz').astype(int)
        for m in ['order', 'cos2theta', 'entropy', 'crossing', 'dominance']:
            r = smf.ols(f'{m} ~ C(experiment) + thz', S).fit(); e = S.groupby(['experiment', 'thz'])[m].mean().unstack(); de = e[1] - e[0]
            cm_ = S[S.thz == 0].groupby('experiment')[m].mean(); above = int((S[S.thz == 1][m].values > S[S.thz == 1].experiment.map(cm_).values).sum())
            trows.append(dict(group=g, metric=m, ctrl=S[S.thz == 0][m].mean(), thz=S[S.thz == 1][m].mean(), diff_THz=r.params['thz'], ci_lo=r.conf_int().loc['thz'][0], ci_hi=r.conf_int().loc['thz'][1], p_8v8=r.pvalues['thz'], per_exp=' / '.join(f'{v:+.3f}' for v in de.values), THz_sheets_above_ctrl=f'{above}/8'))
    T = pd.DataFrame(trows); T.to_csv(os.path.join(out, 'bank20_tests.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(T.round(4).to_string())
else:
    PX = 0.275 * 20 / 60; WIN = 24; SA, SL = 1.5, 8.0; SRC = {'20260914': 'x60_mosaics/0914', '20260919': 'x60_mosaics/0919', '20261022': 'wh6/x60_raw'}
    BANDS = [(0, 2), (2, 10), (10, 30)]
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
            dw = filters.gaussian(ndi.distance_transform_edt(~wound).astype(np.float32), 20.0, preserve_range=True); beta = np.arctan2(ndi.sobel(dw, axis=1), ndi.sobel(dw, axis=0)); del dw
            tangent = (beta + np.pi / 2) % np.pi      # local edge tangent direction (row-axis angle convention)
            st = bank(B, SA, SL); floor = noise_floor(st, wound & (ndi.distance_transform_edt(~sheet) * PX > 15), WIN); del B
            ey, ex = np.where(edge); segs = np.unique(np.floor(ex * PX / 50).astype(int))
            for lo, hi in BANDS:
                band = sheet & (dm >= lo) & (dm < hi)
                for s_ in segs:
                    x0, x1 = int(s_ * 50 / PX), int((s_ + 1) * 50 / PX); m = np.zeros_like(band); m[:, x0:x1] = band[:, x0:x1]
                    if m.sum() < 3000: continue
                    d = region_metrics(st, m, WIN, floor, rot=tangent)
                    if d is None: continue
                    rows.append(dict(experiment=exp, image=name, condition=cond, side=side, band_lo=lo, band_hi=hi, segment=int(s_), area_um2=float(m.sum() * PX ** 2), floor=floor, **d))
            print(exp, name, 'floor', round(floor, 3), flush=True); del st
            pd.DataFrame(rows).to_csv(os.path.join(out, 'bank60_segments.csv'), index=False, float_format='%.5g')
    R = pd.DataFrame(rows)
    S = R.groupby(['experiment', 'image', 'condition', 'side', 'band_lo', 'band_hi']).apply(lambda g: pd.Series({m: np.average(g[m], weights=g.n_windows) for m in ['order', 'order_rel', 'cos2delta', 'entropy', 'crossing', 'dominance']} | {'n_windows': g.n_windows.sum()})).reset_index()
    S.to_csv(os.path.join(out, 'bank60_sheets.csv'), index=False, float_format='%.5g'); trows = []
    for (lo, hi), g in S.groupby(['band_lo', 'band_hi']):
        for m in ['order', 'order_rel', 'cos2delta', 'entropy', 'crossing', 'dominance']:
            t = g.copy(); t['thz'] = (t.condition == 'withTHz').astype(int); r = smf.ols(f'{m} ~ C(experiment) + thz', t).fit()
            e = t.groupby(['experiment', 'thz'])[m].mean().unstack(); de = e[1] - e[0]; cm_ = t[t.thz == 0].groupby('experiment')[m].mean(); above = int((t[t.thz == 1][m].values > t[t.thz == 1].experiment.map(cm_).values).sum())
            trows.append(dict(band_um=f'{lo}-{hi}', metric=m, ctrl=t[t.thz == 0][m].mean(), thz=t[t.thz == 1][m].mean(), diff_THz=r.params['thz'], ci_lo=r.conf_int().loc['thz'][0], ci_hi=r.conf_int().loc['thz'][1], p_6v6=r.pvalues['thz'], per_exp=' / '.join(f'{v:+.3f}' for v in de.values), THz_sheets_above_ctrl=f'{above}/6'))
    T = pd.DataFrame(trows); T.to_csv(os.path.join(out, 'bank60_tests.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(T.round(4).to_string())
