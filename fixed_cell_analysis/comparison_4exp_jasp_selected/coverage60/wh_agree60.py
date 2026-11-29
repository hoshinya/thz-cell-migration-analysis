"""60x vs 20x agreement test of fibre-orientation metrics on the same cells.
For every selected leading-edge cell whose 20x mask lies entirely inside the 60x mosaic (coverage60), the 20x mask is mapped
into the 60x mosaic (piecewise registration from coverage60/registration.json) and the line-filter-bank metrics are computed
on the 60x crop: (A) 60x native (s_across 1.5 px, s_along 8 px, 2.2-um windows), (B) 60x native with 3.3-um windows,
(C) 60x crop block-averaged 3x3 to the 20x pixel size and analysed with the 20x parameters (s_across 1.0, s_along 3.0, 12-px windows).
Metrics: orientational order |sum p e^{2i theta}| and <cos 2theta> relative to the image row axis (migration axis), as in bank20.
Outputs <out>/agree_cells.csv, agree_tests.csv, fig_agree60.png.  Usage: python wh7/wh_agree60.py <out>"""
import os, sys, json, numpy as np, pandas as pd, tifffile, cv2, warnings
from scipy import ndimage as ndi
from scipy.stats import pearsonr, spearmanr
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, 'wh7'); from wh_orient_bank import responses; from wh_cortex_contrast20 import SETS
warnings.filterwarnings('ignore'); out = sys.argv[1]; os.makedirs(out, exist_ok=True)
NA = 18; ANG = np.arange(NA) * np.pi / NA; PX20 = 0.275
REG = json.load(open('cmp4sel_cov_pw2/registration.json')); COV = pd.read_csv('cmp4sel_cov_pw2/coverage_cells.csv', dtype={'experiment': str})
B20 = pd.read_csv('cmp4sel_bank/bank20_cells.csv', dtype={'experiment': str})
VARIANTS = {'A60_w2.2': dict(sa=1.5, sl=8.0, win=24, ds=1), 'B60_w3.3': dict(sa=1.5, sl=8.0, win=36, ds=1), 'C60ds3_20xparams': dict(sa=1.0, sl=3.0, win=12, ds=3)}
rng = np.random.default_rng(0)

def stack(img, sa, sl):
    st, _ = responses(img.astype(np.float32), sa, sl, NA); return np.clip(st - st.min(axis=0, keepdims=True), 0, None)

def metrics(st, mask, win, floor):
    H, W = mask.shape; acc = np.zeros(NA); n = 0; nb = 0
    for y in range(0, H - win + 1, win):
        for x in range(0, W - win + 1, win):
            if mask[y:y + win, x:x + win].mean() < 0.8: continue
            nb += 1; prof = st[:, y:y + win, x:x + win].mean(axis=(1, 2))
            if prof.max() <= floor: continue
            acc += prof; n += 1
    if n < 3: return None
    p = acc / acc.sum(); z = np.sum(p * np.exp(2j * ANG)); return dict(n_windows=n, n_blocks=nb, order=float(abs(z)), cos2theta=float(z.real))

def floor_from_patches(patches, sa, sl, win, ds):
    """robust noise floor: per-patch 99th percentile of window maxima, median over patches (debris-containing patches are outvoted)"""
    per = []
    for P in patches:
        if ds > 1: P = P[:P.shape[0] // ds * ds, :P.shape[1] // ds * ds].reshape(P.shape[0] // ds, ds, P.shape[1] // ds, ds).mean(axis=(1, 3))
        st = stack(P, sa, sl); vals = []
        for y in range(8, P.shape[0] - win - 8, win):
            for x in range(8, P.shape[1] - win - 8, win): vals.append(st[:, y:y + win, x:x + win].mean(axis=(1, 2)).max())
        if vals: per.append(np.percentile(vals, 99))
    return float(np.median(per))

rows = []
for exp, img, src, tidf, mstem, pdir, srcname in SETS:
    key = f'{exp}_{img}'
    if key not in REG: continue
    chunks = [c for c in REG[key]['chunks'] if c.get('consensus')]
    cm = pd.read_csv(f'{pdir}/cell_measurements.csv'); cm = cm[cm.source_file == srcname]; cname = cm.image.iloc[0]
    cells_ok = COV[(COV.experiment == exp) & (COV.image == cname) & (COV.group == 'edge') & (COV.fully_covered)]
    if len(cells_ok) == 0: continue
    cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32); nuc = tifffile.imread(mstem + '_cp_nuclei.tif').astype(np.int32)
    if src[0] == 'stack': a = tifffile.imread(src[1]); PH = a[1].astype(np.float32); del a
    else: PH = tifffile.imread(src[2]).astype(np.float32)
    tid = tifffile.imread(tidf); tidP = tid[1] if tid.ndim == 3 else tid
    H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1]); PH, cell, nuc, tidP = PH[:H, :W], cell[:H, :W], nuc[:H, :W], tidP[:H, :W]
    tb = pd.read_csv(f'{pdir}/{cname}_tile_backgrounds.csv'); tb = tb[tb.channel == 'actin']; bg20 = np.full((H, W), cm.background_actin.iloc[0], np.float32)
    for _, rr in tb.iterrows(): bg20[tidP == rr.tile] = rr.background
    A20 = np.clip(PH - bg20, 0, None); valid20 = PH > 0
    # wound (free area) and distance to the free edge in 20x
    from skimage import filters as skf, measure as skm
    fg = (cell > 0) | (skf.gaussian(A20, 3, preserve_range=True) > np.percentile(A20[cell > 0], 10))
    lab_ = skm.label(~fg & valid20); sz = np.bincount(lab_.ravel()); sz[0] = 0; wound20 = lab_ == sz.argmax()
    dist20 = ndi.distance_transform_edt(~wound20) * PX20      # um from the free edge
    st20 = stack(A20, 1.0, 3.0)
    wy, wx = np.nonzero(wound20[::12, ::12]); vals = []
    for i in rng.permutation(len(wy))[:3000]:
        y, x = wy[i] * 12, wx[i] * 12
        if y + 12 <= H and x + 12 <= W and wound20[y:y + 12, x:x + 12].all(): vals.append(st20[:, y:y + 12, x:x + 12].mean(axis=(1, 2)).max())
    floor20 = float(np.percentile(vals, 99)) if vals else 0.0
    A60 = tifffile.imread(REG[key]['mosaic']).astype(np.float32); H60, W60 = A60.shape
    # wound samples in 60x: map 20x pixels that are far from any cell (distance > 40 px = 11 um) into 60x
    far = ndi.distance_transform_edt(cell == 0) > 40; patches = []
    ys, xs = np.nonzero(far[::8, ::8]); idx = rng.permutation(len(ys))[:400]
    for i in idx:
        Y, X = ys[i] * 8, xs[i] * 8
        c = next((c for c in chunks if c['x0'] <= X < c['x0'] + c['w'] and c['y0'] <= Y < c['y0'] + c['h']), None)
        if c is None: continue
        x60 = int(c['x_start'] + (X - c['x0']) * c['scale']); y60 = int((Y - c['y0']) * c['scale'])
        if 0 <= y60 - 150 and y60 + 150 < H60 and 0 <= x60 - 150 and x60 + 150 < W60:
            P = A60[y60 - 150:y60 + 150, x60 - 150:x60 + 150]
            if (P > 0).all(): patches.append(P)
        if len(patches) >= 24: break
    if len(patches) < 3: print(key, 'no wound patches'); continue
    bg = float(np.median(np.concatenate([p.ravel() for p in patches]))); patches = [np.clip(p - bg, 0, None) for p in patches if np.percentile(p, 95) < bg * 1.3]
    floors = {v: floor_from_patches(patches, **{k: VARIANTS[v][k] for k in ('sa', 'sl', 'win', 'ds')}) for v in VARIANTS}
    print(key, 'bg', round(bg), 'floors', {k: round(f, 3) for k, f in floors.items()}, 'cells', len(cells_ok), flush=True)
    objs = ndi.find_objects(cell)
    for _, r in cells_ok.iterrows():
        lab = int(r.label); sl = objs[lab - 1]; m20 = (cell[sl] == lab) & ~ndi.binary_dilation(nuc[sl] == lab, iterations=2)
        cy, cx = ndi.center_of_mass(cell[sl] == lab); Y, X = sl[0].start + cy, sl[1].start + cx
        c = next((c for c in chunks if c['x0'] <= X < c['x0'] + c['w']), None)
        if c is None: continue
        s = c['scale']; x60a = c['x_start'] + (sl[1].start - c['x0']) * s; y60a = (sl[0].start - c['y0']) * s
        h60, w60 = int(round(m20.shape[0] * s)), int(round(m20.shape[1] * s)); m60 = cv2.resize(m20.astype(np.uint8), (w60, h60), interpolation=cv2.INTER_NEAREST) > 0
        pad = 40; ya, xa = int(round(y60a)) - pad, int(round(x60a)) - pad; yb, xb = ya + h60 + 2 * pad, xa + w60 + 2 * pad
        if ya < 0 or xa < 0 or yb > H60 or xb > W60: continue
        crop = np.clip(A60[ya:yb, xa:xb] - bg, 0, None); mk = np.zeros(crop.shape, bool); mk[pad:pad + h60, pad:pad + w60] = m60
        if (A60[ya:yb, xa:xb][mk] <= 0).mean() > 0.01: continue
        rec = dict(experiment=exp, image=cname, raw=img, condition=r.condition, side=r.side, label=lab, area_um2=r.area_um2, mean60=float(crop[mk].mean()))
        d20 = dist20[sl]; zedge20 = m20 & (d20 <= 10); zbody20 = m20 & (d20 > 10)
        d60 = cv2.resize(d20.astype(np.float32), (w60, h60), interpolation=cv2.INTER_LINEAR); dk = np.full(crop.shape, 1e9, np.float32); dk[pad:pad + h60, pad:pad + w60] = d60
        zones60 = {'whole': mk, 'edge10': mk & (dk <= 10), 'body': mk & (dk > 10)}; zones20 = {'whole': m20, 'edge10': zedge20, 'body': zbody20}
        rec['frac_edge10'] = float(zedge20.sum() / max(1, m20.sum())); rec['mean20'] = float(A20[sl][m20].mean())
        # sharpness: std of band-pass (sigma 1-3 px) divided by local mean, within the cell mask
        a20 = A20[sl]; hp20 = ndi.gaussian_filter(a20, 1.0) - ndi.gaussian_filter(a20, 3.0); rec['sharp20'] = float(hp20[m20].std() / (a20[m20].mean() + 1e-6))
        hp60 = ndi.gaussian_filter(crop, 1.5) - ndi.gaussian_filter(crop, 4.5); rec['sharp60'] = float(hp60[mk].std() / (crop[mk].mean() + 1e-6))
        for zn, zm in zones20.items():
            met = metrics(st20[:, sl[0], sl[1]], zm, 12, floor20)
            if met: rec.update({f'P20_{zn}_{k}': val for k, val in met.items()})
        for zn, zm in zones60.items():
            if zn == 'whole': continue
            st = stack(crop, 1.5, 8.0); met = metrics(st, zm, 24, floors['A60_w2.2']); del st
            if met: rec.update({f'A60_{zn}_{k}': val for k, val in met.items()})
        for v, prm in VARIANTS.items():
            if prm['ds'] > 1:
                d = prm['ds']; cc = crop[:crop.shape[0] // d * d, :crop.shape[1] // d * d].reshape(crop.shape[0] // d, d, crop.shape[1] // d, d).mean(axis=(1, 3))
                mm = mk[:mk.shape[0] // d * d, :mk.shape[1] // d * d].reshape(mk.shape[0] // d, d, mk.shape[1] // d, d).mean(axis=(1, 3)) > 0.5
            else: cc, mm = crop, mk
            st = stack(cc, prm['sa'], prm['sl']); met = metrics(st, mm, prm['win'], floors[v]); del st
            if met: rec.update({f'{v}_{k}': val for k, val in met.items()})
        rows.append(rec)
    del A60, cell, nuc, st20, A20, PH
D = pd.DataFrame(rows); D = D.merge(B20[['experiment', 'image', 'label', 'order', 'cos2theta', 'n_windows']].rename(columns={'order': 'order20', 'cos2theta': 'cos2theta20', 'n_windows': 'n_windows20'}), on=['experiment', 'image', 'label'], how='left')
D.to_csv(os.path.join(out, 'agree_cells.csv'), index=False, float_format='%.5g'); print(len(D), 'cells')
# ---- agreement statistics
trows = []
for v in VARIANTS:
    for m in ['order', 'cos2theta']:
        a, b = D[f'{v}_{m}'], D[f'{m}20']; ok = a.notna() & b.notna(); a, b = a[ok], b[ok]
        pr, sp = pearsonr(a, b), spearmanr(a, b)
        S = D[ok].groupby(['experiment', 'condition', 'side']).agg(m60=(f'{v}_{m}', 'mean'), m20=(f'{m}20', 'mean'), n=('label', 'size')).reset_index(); S['thz'] = (S.condition == 'withTHz').astype(int)
        r60 = smf.ols('m60 ~ C(experiment) + thz', S).fit(); r20 = smf.ols('m20 ~ C(experiment) + thz', S).fit(); rs = pearsonr(S.m60, S.m20)
        trows.append(dict(variant=v, metric=m, n_cells=int(ok.sum()), pearson_r_cells=pr[0], spearman_r_cells=sp[0], mean60=a.mean(), mean20=b.mean(), sheet_r=rs[0],
                          thz_diff_60=r60.params['thz'], thz_p_60=r60.pvalues['thz'], thz_diff_20_samecells=r20.params['thz'], thz_p_20_samecells=r20.pvalues['thz']))
for v, m in [('P20_whole', 'order'), ('P20_edge10', 'order'), ('P20_body', 'order'), ('A60_edge10', 'order'), ('A60_body', 'order'), ('P20_whole', 'cos2theta'), ('P20_edge10', 'cos2theta'), ('A60_edge10', 'cos2theta'), ('P20_body', 'cos2theta'), ('A60_body', 'cos2theta')]:
    col = f'{v}_{m}'
    if col not in D: continue
    S = D[D[col].notna()].groupby(['experiment', 'condition', 'side']).agg(val=(col, 'mean'), n=('label', 'size')).reset_index(); S['thz'] = (S.condition == 'withTHz').astype(int)
    r = smf.ols('val ~ C(experiment) + thz', S).fit(); trows.append(dict(variant=v, metric=m, n_cells=int(D[col].notna().sum()), mean60=np.nan, mean20=D[col].mean(), thz_diff_60=r.params['thz'], thz_p_60=r.pvalues['thz']))
for col in ['sharp20', 'sharp60', 'mean20', 'mean60']:
    S = D.groupby(['experiment', 'condition', 'side']).agg(val=(col, 'mean')).reset_index(); S['thz'] = (S.condition == 'withTHz').astype(int); S['lv'] = np.log(S.val)
    r = smf.ols('lv ~ C(experiment) + thz', S).fit(); trows.append(dict(variant=col, metric='log-ratio', n_cells=len(D), thz_diff_60=np.exp(r.params['thz']), thz_p_60=r.pvalues['thz']))
# agreement of edge-zone metrics between 20x and 60x
for m in ['order', 'cos2theta']:
    a, b = D[f'A60_edge10_{m}'], D[f'P20_edge10_{m}']; ok = a.notna() & b.notna()
    trows.append(dict(variant='edge10 60x vs 20x', metric=m, n_cells=int(ok.sum()), pearson_r_cells=pearsonr(a[ok], b[ok])[0], spearman_r_cells=spearmanr(a[ok], b[ok])[0]))
T = pd.DataFrame(trows); T.to_csv(os.path.join(out, 'agree_tests.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(T.round(3).to_string())
# ---- figure
fig, axs = plt.subplots(2, 3, figsize=(13, 8)); COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}
for j, v in enumerate(VARIANTS):
    for i, m in enumerate(['order', 'cos2theta']):
        ax = axs[i, j]
        for cond in ['woTHz', 'withTHz']:
            d = D[D.condition == cond]; ax.scatter(d[f'{m}20'], d[f'{v}_{m}'], s=12, alpha=0.6, color=COL[cond], label=cond)
        t = T[(T.variant == v) & (T.metric == m)].iloc[0]; lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, 'k--', lw=0.8); ax.set_xlabel(f'{m} (20x, per cell)'); ax.set_ylabel(f'{m} ({v})'); ax.set_title(f'{v}: r = {t.pearson_r_cells:.2f} (Spearman {t.spearman_r_cells:.2f}), n = {t.n_cells}', fontsize=9)
        if i == 0 and j == 0: ax.legend(fontsize=8)
fig.suptitle('Leading-edge cells fully inside the 60x field: fibre-orientation metrics from 60x vs 20x on the same cell masks', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_agree60.png'), dpi=130)
