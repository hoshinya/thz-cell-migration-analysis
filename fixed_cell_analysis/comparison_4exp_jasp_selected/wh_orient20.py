"""Threshold-free fibre orientation metrics per selected cell on the 20x gain-free raw-tile mosaics (same recipe as the 60x analysis):
structure tensor of log1p(background-subtracted phalloidin) (gradient sigma 1 px, integration sigma 3 px = 0.8 um) ->
local fibre orientation theta (relative to the migration axis = image rows; 0 = along migration, 90 deg = parallel to the wound edge)
and coherency (0 isotropic .. 1 perfectly parallel locally). Per cell over the cytoplasm (cell mask minus dilated nucleus, > 2 px inside
the outline):
  coherency  = mean coherency (local parallelness)
  order      = |sum coh * exp(2 i theta)| / sum coh   (how parallel the local orientations are to ONE axis over the whole cell)
  cos2theta  = sum coh * cos(2 theta) / sum coh       (direction of that axis: +1 along migration, -1 parallel to the edge)
Output: orient20_cells.csv, orient20_tests.csv (sheet = unit, 8 vs 8). Usage: python wh_orient20.py <out>"""
import os, sys, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from skimage import morphology, filters, feature
import statsmodels.formula.api as smf
sys.path.insert(0, 'wh7'); from wh_cortex_contrast20 import SETS, SEL, PX
out = sys.argv[1]; os.makedirs(out, exist_ok=True); rows = []
BP_LO, BP_HI, S_INT = float(os.environ.get('BP_LO', 0)), float(os.environ.get('BP_HI', 0)), float(os.environ.get('S_INT', 3.0))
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
    A = np.clip(PH - bg, 0, None)
    if BP_LO > 0: Is = filters.gaussian(A, BP_LO, preserve_range=True) - filters.gaussian(A, BP_HI, preserve_range=True)
    else: Is = filters.gaussian(np.log1p(A), 1.0)
    Axx, Axy, Ayy = feature.structure_tensor(Is, sigma=S_INT, order='rc'); del Is
    theta = 0.5 * np.arctan2(2 * Axy, Axx - Ayy) + np.pi / 2              # fibre angle to the row (migration) axis
    coh = (np.sqrt((Axx - Ayy) ** 2 + 4 * Axy ** 2) / (Axx + Ayy + 1e-9)).astype(np.float32); del Axx, Axy, Ayy
    e2 = np.exp(2j * theta).astype(np.complex64); c2 = np.cos(2 * theta).astype(np.float32); del theta
    sel = SEL[(SEL.experiment == exp) & (SEL.image == cname)]; objs = ndi.find_objects(cell)
    for _, s in sel.iterrows():
        lab = int(s.label); sl = objs[lab - 1]
        if sl is None: continue
        m = cell[sl] == lab; n = morphology.dilation(nuc[sl] == lab, morphology.disk(2)); din = ndi.distance_transform_edt(m)
        cyto = m & ~n & (din > 2)
        if cyto.sum() < 100: continue
        w = coh[sl][cyto]
        rows.append(dict(experiment=exp, image=cname, condition=s.condition, side=s.side, group=s.group, label=lab, n_px=int(cyto.sum()),
                         coherency=float(w.mean()), order=float(np.abs((w * e2[sl][cyto]).sum()) / w.sum()), cos2theta=float((w * c2[sl][cyto]).sum() / w.sum()),
                         intensity_mean=float(A[sl][cyto].mean())))
    print(exp, cname, len(sel), flush=True)
    del PH, A, coh, e2, c2
CC = pd.DataFrame(rows); CC.to_csv(os.path.join(out, 'orient20_cells.csv'), index=False, float_format='%.5g')
trows = []
for g in ['edge', 'follower']:
    S = CC[CC.group == g].groupby(['experiment', 'condition', 'side']).agg(coherency=('coherency', 'mean'), order=('order', 'mean'), cos2theta=('cos2theta', 'mean'), n=('label', 'size')).reset_index(); S['thz'] = (S.condition == 'withTHz').astype(int)
    for m in ['coherency', 'order', 'cos2theta']:
        r = smf.ols(f'{m} ~ C(experiment) + thz', S).fit(); e = S.groupby(['experiment', 'thz'])[m].mean().unstack(); de = e[1] - e[0]
        cm_ = S[S.thz == 0].groupby('experiment')[m].mean(); above = int((S[S.thz == 1][m].values > S[S.thz == 1].experiment.map(cm_).values).sum())
        trows.append(dict(group=g, metric=m, ctrl_mean_of_sheets=S[S.thz == 0][m].mean(), thz_mean_of_sheets=S[S.thz == 1][m].mean(), diff_THz=r.params['thz'], ci_lo=r.conf_int().loc['thz'][0], ci_hi=r.conf_int().loc['thz'][1], p_8v8=r.pvalues['thz'],
                          per_exp=' / '.join(f'{v:+.3f}' for v in de.values), THz_sheets_above_ctrl=f'{above}/8'))
T = pd.DataFrame(trows); T.to_csv(os.path.join(out, 'orient20_tests.csv'), index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(T.round(4).to_string())
