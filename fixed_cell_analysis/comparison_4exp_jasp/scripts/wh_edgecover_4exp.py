"""Cell-mask coverage of the leading-edge band (0-20 um from the wound, inside the sheet) and of the edge cells' own territory, Exp. 1-4."""
import os, sys, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from skimage import morphology, segmentation
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wh'))
from wh_polarity import sheet_mask
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wh_arealevel.py')).read()
PX = 0.275; O = '/mnt/user-data/outputs/raw_tiles'; U = '/mnt/user-data/uploads/Actin Imaging analysis'
exec(src[src.index('CANON = '):src.index('trows, irows')])
rows = []
for exp, img, s, tidf, mstem, pdir, srcname in SETS:
    if s[0] == 'stack': a = tifffile.imread(s[1]); HO, PH = a[0].astype(np.float32), a[1].astype(np.float32)
    else: HO = tifffile.imread(s[1]).astype(np.float32); PH = tifffile.imread(s[2]).astype(np.float32)
    cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32); nuc = tifffile.imread(mstem + '_cp_nuclei.tif').astype(np.int32)
    H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1]); HO, PH, cell, nuc = HO[:H, :W], PH[:H, :W], cell[:H, :W], nuc[:H, :W]
    valid = ~((HO == 0) & (PH == 0)); valid = morphology.binary_erosion(valid, morphology.disk(5))
    lo, hi = np.percentile(PH[valid], [1, 99.9]); G = np.clip((PH - lo) / (hi - lo + 1e-6), 0, 1) * 255
    sheet = sheet_mask(G, valid) | (cell > 0)
    lab, _ = ndi.label((~sheet) & valid); sz = np.bincount(lab.ravel()); sz[0] = 0; wound = lab == sz.argmax()
    dw = ndi.distance_transform_edt(~wound) * PX
    near_nuc = ndi.distance_transform_edt(nuc == 0) * PX < 40
    band = sheet & valid & (dw > 1) & (dw <= 20) & near_nuc & (ndi.distance_transform_edt(valid) * PX > 20)
    rows.append(dict(experiment=exp, image=img, band_area_um2=band.sum() * PX ** 2, edge_band_mask_cover=float((cell[band] > 0).mean())))
    print(rows[-1], flush=True)
D = pd.DataFrame(rows); D.to_csv(sys.argv[1], index=False, float_format='%.4g'); print(D.round(3).to_string())
