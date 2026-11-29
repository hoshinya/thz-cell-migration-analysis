"""(i) Cortical vs cytoplasmic F-actin and (ii) threshold-free fibre contrast, per selected cell, 20x raw-tile mosaics.
Per cell (selected cells only): distance from the cell outline (own Cellpose mask, so shared borders count) -> bands
  cortex 0-1.1 um (0-4 px), sub-cortex 1.1-2.75 um (4-10 px), interior > 2.75 um excluding the nucleus (dilated 2 px), nucleus region.
  mean background-subtracted phalloidin per band; cortex/interior ratio.
Fibre contrast without any threshold: within the cytoplasm (cell minus nucleus, > 1.1 um from the outline) the ratio of the 90th to the
  50th percentile of pixel intensities and the coefficient of variation. If extra F-actin goes preferentially into bundles, p90/p50 rises;
  if all pools scale together it is unchanged.
Output: cortex_contrast_cells.csv, cortex_contrast_tests.csv (sheet = unit, 8 vs 8). Usage: python wh_cortex_contrast20.py <out>"""
import os, sys, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from skimage import morphology
import statsmodels.formula.api as smf
PX = 0.275; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
O = '/mnt/user-data/outputs/raw_tiles'; U = '/mnt/user-data/uploads/Actin Imaging analysis'
SETS = []
for c, m in [('withTHz_Down', 'THz_Down_16bit'), ('withTHz_Up', 'THz_Up_16bitUp'), ('woTHz_Down', 'woTHz_Down_16bit'), ('woTHz_Up', 'woTHz_Up_16bit')]:
    SETS.append(('20260910', c, ('stack', f'{O}/0910/polarity_analysis_raw_tiles/{c}_raw.tif'), f'{O}/0910/polarity_analysis_raw_tiles/{c}_raw_tileid.tif', f'{U}/20260910 WH 固定/cellpose_masks/{m}', 'wh/raw_tiles_stacks/polarity_analysis_cellpose', f'{c}_raw'))
for e, d, pdir in [('20260914', '0914', 'wh2'), ('20260919', '0919', 'wh3')]:
    for c in ['THzON_Down', 'THzON_Up', 'THzOFF_Down', 'THzOFF_Up']:
        b = f'{O}/{d}/polarity_analysis_raw_tiles/{c}_raw16bit'
        SETS.append((e, c, ('pair', b + '_HO.tif', b + '_PH.tif'), b + '_tileid.tif', f'{U}/2026{d} WH 固定/cellpose_masks/{c}_raw16bit', f'{pdir}/stacks_tiles/polarity_analysis_cellpose', f'{c}_raw16bit'))
for c in ['THz_Down', 'THz_Up', 'Cont_Down', 'Cont_Up']:
    SETS.append(('20261022', c, ('stack', f'wh6/stacks_tiles/{c}_raw16bit.tif'), f'wh6/stacks_tiles/{c}_raw16bit_tileid.tif', f'wh6/cellpose_masks/{c}_raw16bit', 'wh6/stacks_tiles/polarity_analysis_cellpose', f'{c}_raw16bit'))
SEL = pd.read_csv('cmp4sel/cells_merged_norm.csv', dtype={'experiment': str})
rows = []
if os.path.exists(os.path.join(out, 'cortex_contrast_cells.csv')) and '--stats' in sys.argv: SETS = []
for exp, img, src, tidf, mstem, pdir, srcname in SETS:
    if src[0] == 'stack': a = tifffile.imread(src[1]); PH = a[1].astype(np.float32); del a
    else: PH = tifffile.imread(src[2]).astype(np.float32)
    tid = tifffile.imread(tidf); tidP = tid[1] if tid.ndim == 3 else tid
    cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32); nuc = tifffile.imread(mstem + '_cp_nuclei.tif').astype(np.int32)
    H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1]); PH, cell, nuc, tidP = PH[:H, :W], cell[:H, :W], nuc[:H, :W], tidP[:H, :W]
    cm = pd.read_csv(f'{pdir}/cell_measurements.csv'); cm = cm[cm.source_file == srcname]; cname = cm.image.iloc[0]
    tb = pd.read_csv(f'{pdir}/{cname}_tile_backgrounds.csv'); tb = tb[tb.channel == 'actin']
    bg = np.full((H, W), cm.background_actin.iloc[0], np.float32)
    for _, r in tb.iterrows(): bg[tidP == r.tile] = r.background
    P = PH - bg
    sel = SEL[(SEL.experiment == exp) & (SEL.image == cname)]
    objs = ndi.find_objects(cell)
    for _, s in sel.iterrows():
        lab = int(s.label); sl = objs[lab - 1]
        if sl is None: continue
        sl = (slice(max(sl[0].start - 3, 0), sl[0].stop + 3), slice(max(sl[1].start - 3, 0), sl[1].stop + 3))
        m = cell[sl] == lab; n = nuc[sl] == lab; p = P[sl]
        if m.sum() < 50: continue
        din = ndi.distance_transform_edt(m)                    # px from the outline, inside the mask (shared borders included)
        nucd = morphology.dilation(n, morphology.disk(2))
        cortex = m & (din <= 4); sub = m & (din > 4) & (din <= 10) & ~nucd; interior = m & (din > 10) & ~nucd; cyto = m & (din > 4) & ~nucd
        v = p[cyto]
        rows.append(dict(experiment=exp, image=cname, condition=s.condition, side=s.side, group=s.group, label=lab, area_um2=float(m.sum() * PX ** 2),
                         cortex_mean=float(p[cortex].mean()) if cortex.sum() > 10 else np.nan, subcortex_mean=float(p[sub].mean()) if sub.sum() > 10 else np.nan,
                         interior_mean=float(p[interior].mean()) if interior.sum() > 30 else np.nan, nucleus_mean=float(p[n].mean()) if n.sum() > 10 else np.nan,
                         cell_mean=float(p[m].mean()), cyto_p50=float(np.percentile(v, 50)) if len(v) > 50 else np.nan, cyto_p90=float(np.percentile(v, 90)) if len(v) > 50 else np.nan,
                         cyto_cv=float(v.std() / v.mean()) if len(v) > 50 and v.mean() > 0 else np.nan, n_px_interior=int(interior.sum())))
    print(exp, cname, len(sel), 'cells', flush=True)
CC = pd.read_csv(os.path.join(out, 'cortex_contrast_cells.csv'), dtype={'experiment': str}) if not rows else pd.DataFrame(rows); CC['cortex_over_interior'] = CC.cortex_mean / CC.interior_mean; CC['p90_over_p50'] = CC.cyto_p90 / CC.cyto_p50
CC.to_csv(os.path.join(out, 'cortex_contrast_cells.csv'), index=False, float_format='%.5g')
trows = []
for g in ['edge', 'follower']:
    S = CC[CC.group == g].groupby(['experiment', 'condition', 'side']).agg(cortex=('cortex_mean', 'mean'), subcortex=('subcortex_mean', 'mean'), interior=('interior_mean', 'mean'), nucleus=('nucleus_mean', 'mean'),
                                                                        c_over_i=('cortex_over_interior', lambda v: np.exp(np.log(v).mean())), p90_p50=('p90_over_p50', 'mean'), cv=('cyto_cv', 'mean'), n=('label', 'size')).reset_index()
    S['thz'] = (S.condition == 'withTHz').astype(int)
    for m, lab in [('cortex', 'F-actin, cortex 0-1.1 um'), ('subcortex', 'F-actin, 1.1-2.75 um'), ('interior', 'F-actin, interior > 2.75 um (no nucleus)'), ('nucleus', 'F-actin over nucleus'), ('c_over_i', 'cortex / interior ratio'), ('p90_p50', 'cytoplasm p90/p50 (fibre contrast)'), ('cv', 'cytoplasm CV')]:
        t = S.dropna(subset=[m]).copy(); t['y'] = np.log(t[m]); r = smf.ols('y ~ C(experiment) + thz', t).fit()
        e = t.groupby(['experiment', 'thz']).y.mean().unstack(); de = e[1] - e[0]; cm_ = t[t.thz == 0].groupby('experiment').y.mean(); above = int((t[t.thz == 1].y.values > t[t.thz == 1].experiment.map(cm_).values).sum())
        trows.append(dict(group=g, metric=lab, ctrl_mean_of_sheets=np.exp(t[t.thz == 0].y.mean()), thz_mean_of_sheets=np.exp(t[t.thz == 1].y.mean()), ratio_THz=np.exp(r.params['thz']), ci_lo=np.exp(r.conf_int().loc['thz'][0]), ci_hi=np.exp(r.conf_int().loc['thz'][1]), p_8v8=r.pvalues['thz'], per_exp=' / '.join(f'{np.exp(v):.3f}' for v in de.values), THz_sheets_above_ctrl=f'{above}/8'))
T = pd.DataFrame(trows); T.to_csv(os.path.join(out, 'cortex_contrast_tests.csv'), index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(T.round(3).to_string())
