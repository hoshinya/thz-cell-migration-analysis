"""Mask-free (follower) phalloidin per unit area vs nucleus density, Exp. 1-4.
Follower region = sheet pixels > 50 um from the wound and < 20 um from a Cellpose nucleus (excludes cell-free bright corners).
Per source tile (unit): background-subtracted PH per area (per-tile wound background), nuclei per mm2 (Cellpose nucleus centroids),
PH per nucleus = sum / n_nuclei (F-actin per cell without cell masks), Hoechst per nucleus area as staining control.
Edge cells: from the cell masks (complete for edge cells): mean (per area), total (per cell), area.
Output: arealevel_tiles.csv, arealevel_images.csv"""
import os, sys, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from skimage import morphology, measure
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wh'))
from wh_polarity import sheet_mask
PX = 0.275; O = '/mnt/user-data/outputs/raw_tiles'; U = '/mnt/user-data/uploads/Actin Imaging analysis'
CANON = {'withTHz': 'withTHz', 'woTHz': 'woTHz', 'THzON': 'withTHz', 'THzOFF': 'woTHz', 'THz': 'withTHz', 'Cont': 'woTHz', 'Jasp': 'Jasp'}
SETS = []
for c, m in [('withTHz_Down', 'THz_Down_16bit'), ('withTHz_Up', 'THz_Up_16bitUp'), ('woTHz_Down', 'woTHz_Down_16bit'), ('woTHz_Up', 'woTHz_Up_16bit')]:
    SETS.append(('Exp1', c, ('stack', f'{O}/0910/polarity_analysis_raw_tiles/{c}_raw.tif'), f'{O}/0910/polarity_analysis_raw_tiles/{c}_raw_tileid.tif',
                 f'{U}/20260910 WH 固定/cellpose_masks/{m}', 'wh/raw_tiles_stacks/polarity_analysis_cellpose', f'{c}_raw'))
for e, d, pdir in [('Exp2', '0914', 'wh2'), ('Exp3', '0919', 'wh3')]:
    for c in ['THzON_Down', 'THzON_Up', 'THzOFF_Down', 'THzOFF_Up']:
        b = f'{O}/{d}/polarity_analysis_raw_tiles/{c}_raw16bit'
        SETS.append((e, c, ('pair', b + '_HO.tif', b + '_PH.tif'), b + '_tileid.tif', f'{U}/2026{d} WH 固定/cellpose_masks/{c}_raw16bit', f'{pdir}/stacks_tiles/polarity_analysis_cellpose', f'{c}_raw16bit'))
for c in ['THz_Down', 'THz_Up', 'Cont_Down', 'Cont_Up', 'Jasp_Down', 'Jasp_Up']:
    SETS.append(('Exp4', c, ('stack', f'wh6/stacks_tiles/{c}_raw16bit.tif'), f'wh6/stacks_tiles/{c}_raw16bit_tileid.tif', f'wh6/cellpose_masks/{c}_raw16bit',
                 'wh6/stacks_tiles/polarity_analysis_cellpose', f'{c}_raw16bit'))
trows, irows = [], []
for exp, img, src, tidf, mstem, pdir, srcname in SETS:
    cond = CANON[img.split('_')[0]]; side = img.split('_')[1]
    if src[0] == 'stack': a = tifffile.imread(src[1]); HO, PH = a[0].astype(np.float32), a[1].astype(np.float32)
    else: HO = tifffile.imread(src[1]).astype(np.float32); PH = tifffile.imread(src[2]).astype(np.float32)
    tid = tifffile.imread(tidf); tidH, tidP = tid[0], tid[1]
    cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32); nuc = tifffile.imread(mstem + '_cp_nuclei.tif').astype(np.int32)
    H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1])
    HO, PH, cell, nuc, tidH, tidP = HO[:H, :W], PH[:H, :W], cell[:H, :W], nuc[:H, :W], tidH[:H, :W], tidP[:H, :W]
    cm = pd.read_csv(f'{pdir}/cell_measurements.csv'); cm = cm[cm.source_file == srcname]
    tb = pd.read_csv(f'{pdir}/{cm.image.iloc[0]}_tile_backgrounds.csv')
    bgP = np.full((H, W), cm.background_actin.iloc[0], np.float32); bgH = np.full((H, W), cm.background_hoechst.iloc[0], np.float32)
    for _, r in tb.iterrows():
        (bgP if r.channel == 'actin' else bgH)[(tidP if r.channel == 'actin' else tidH) == r.tile] = r.background
    P = PH - bgP; Hn = HO - bgH
    valid = ~((HO == 0) & (PH == 0)); valid = morphology.binary_erosion(valid, morphology.disk(5))
    lo, hi = np.percentile(PH[valid], [1, 99.9]); G = np.clip((PH - lo) / (hi - lo + 1e-6), 0, 1) * 255
    sheet = sheet_mask(G, valid) | (cell > 0)
    lab, _ = ndi.label((~sheet) & valid); sz = np.bincount(lab.ravel()); sz[0] = 0; wound = lab == sz.argmax()
    dw = ndi.distance_transform_edt(~wound) * PX
    near_nuc = ndi.distance_transform_edt(nuc == 0) * PX < 20
    foll = sheet & valid & (dw > 50) & near_nuc
    cen = np.array([p.centroid for p in measure.regionprops(nuc)]).astype(int)
    cmap_ = np.zeros((H, W), np.int32); cmap_[cen[:, 0], cen[:, 1]] = 1
    for t in np.unique(tidP[foll]):
        if t == 0: continue
        m = foll & (tidP == t); n = int(cmap_[m].sum())
        if m.sum() < 40000 or n < 15: continue
        A = m.sum() * PX ** 2
        trows.append(dict(experiment=exp, image=img, condition=cond, side=side, tile=int(t), area_um2=A, n_nuclei=n, nuclei_per_mm2=n / A * 1e6,
                          ph_per_area=float(P[m].mean()), ph_per_nucleus=float(P[m].sum() / n), area_per_nucleus_um2=A / n,
                          ho_nuc_mean=float(Hn[m & (nuc > 0)].mean())))
    e = cm[cm.leading_edge & ~cm.touches_border]
    A = foll.sum() * PX ** 2; n = int(cmap_[foll].sum())
    irows.append(dict(experiment=exp, image=img, condition=cond, side=side, foll_area_mm2=A / 1e6, foll_nuclei_per_mm2=n / A * 1e6,
                      foll_ph_per_area=float(P[foll].mean()), foll_ph_per_nucleus=float(P[foll].sum() / n),
                      foll_ho_nuc=float(Hn[foll & (nuc > 0)].mean()),
                      edge_n=len(e), edge_ph_per_area=e.actin_mean.mean(), edge_ph_per_cell=e.actin_total.mean(), edge_area_um2=e.area_um2.mean(),
                      edge_ho_nuc=e.nuc_hoechst_mean.mean()))
    print(irows[-1], flush=True)
T = pd.DataFrame(trows); I = pd.DataFrame(irows)
out = sys.argv[1]; T.to_csv(os.path.join(out, 'arealevel_tiles.csv'), index=False, float_format='%.5g'); I.to_csv(os.path.join(out, 'arealevel_images.csv'), index=False, float_format='%.5g')
pd.set_option('display.width', 250); print(I.round(3).to_string())
