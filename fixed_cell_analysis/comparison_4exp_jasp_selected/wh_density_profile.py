"""Nucleus density vs distance from the wound edge (Cellpose nuclei, no cell masks), Exp. 1-4. Output: density_profile.csv"""
import os, sys, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from skimage import morphology, measure
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wh'))
from wh_polarity import sheet_mask
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wh_arealevel.py')).read()
PX = 0.275; O = '/mnt/user-data/outputs/raw_tiles'; U = '/mnt/user-data/uploads/Actin Imaging analysis'
exec(src[src.index('CANON = '):src.index('trows, irows')])
BANDS = [0, 50, 100, 200, 300, 450]
rows = []
for exp, img, s, tidf, mstem, pdir, srcname in SETS:
    cond = CANON[img.split('_')[0]]; side = img.split('_')[1]
    if s[0] == 'stack': a = tifffile.imread(s[1]); HO, PH = a[0].astype(np.float32), a[1].astype(np.float32)
    else: HO = tifffile.imread(s[1]).astype(np.float32); PH = tifffile.imread(s[2]).astype(np.float32)
    cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32); nuc = tifffile.imread(mstem + '_cp_nuclei.tif').astype(np.int32)
    H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1]); HO, PH, cell, nuc = HO[:H, :W], PH[:H, :W], cell[:H, :W], nuc[:H, :W]
    valid = ~((HO == 0) & (PH == 0)); valid = morphology.binary_erosion(valid, morphology.disk(5))
    lo, hi = np.percentile(PH[valid], [1, 99.9]); G = np.clip((PH - lo) / (hi - lo + 1e-6), 0, 1) * 255
    sheet = sheet_mask(G, valid) | (cell > 0)
    lab, _ = ndi.label((~sheet) & valid); sz = np.bincount(lab.ravel()); sz[0] = 0; wound = lab == sz.argmax()
    dw = ndi.distance_transform_edt(~wound) * PX
    region = sheet & valid & (ndi.distance_transform_edt(nuc == 0) * PX < 20) & (ndi.distance_transform_edt(valid) * PX > 20)
    cen = np.array([p.centroid for p in measure.regionprops(nuc)]).astype(int)
    ok = region[cen[:, 0], cen[:, 1]]; dc = dw[cen[:, 0], cen[:, 1]][ok]
    for b0, b1 in zip(BANDS[:-1], BANDS[1:]):
        A = (region & (dw >= b0) & (dw < b1)).sum() * PX ** 2 / 1e6
        n = int(((dc >= b0) & (dc < b1)).sum())
        rows.append(dict(experiment=exp, image=img, condition=cond, side=side, band=f'{b0}-{b1}', area_mm2=A, n_nuclei=n, nuclei_per_mm2=n / A if A > 0.005 else np.nan))
    print(exp, img, 'max distance', round(float(dw[region].max())), 'um', flush=True)
D = pd.DataFrame(rows); D.to_csv(sys.argv[1], index=False, float_format='%.4g')
