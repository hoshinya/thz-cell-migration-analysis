"""Why do the Exp. 4 (1022) follower masks cover less of the cells than in Exp. 1-3?
Per image, in the sheet interior (> 30 um from the wound): nucleus density, fraction of the interior covered by Cellpose cell masks,
per-nucleus coverage (cell-mask area / Voronoi territory of its nucleus), and image properties of the phalloidin channel as Cellpose saw it
(per-image 1-99.5 percentile normalisation, as in wh_cellpose.norm): normalised median cytoplasm level, border contrast on the Voronoi
boundaries between nuclei (proxy for visible cell-cell borders).  Output: mask_coverage_check.csv"""
import os, sys, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from skimage import filters, morphology, measure, segmentation
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wh'))
from wh_polarity import sheet_mask
PX = 0.275; O = '/mnt/user-data/outputs/raw_tiles'; U = '/mnt/user-data/uploads/Actin Imaging analysis'
SETS = []
for c, m in [('withTHz_Down', 'THz_Down_16bit'), ('withTHz_Up', 'THz_Up_16bitUp'), ('woTHz_Down', 'woTHz_Down_16bit'), ('woTHz_Up', 'woTHz_Up_16bit')]:
    SETS.append(('Exp1 (0910)', c, ('stack', f'{O}/0910/polarity_analysis_raw_tiles/{c}_raw.tif'), f'{U}/20260910 WH 固定/cellpose_masks/{m}'))
for e, d in [('Exp2 (0914)', '0914'), ('Exp3 (0919)', '0919')]:
    for c in ['THzON_Down', 'THzON_Up', 'THzOFF_Down', 'THzOFF_Up']:
        SETS.append((e, c, ('pair', f'{O}/{d}/polarity_analysis_raw_tiles/{c}_raw16bit_HO.tif', f'{O}/{d}/polarity_analysis_raw_tiles/{c}_raw16bit_PH.tif'),
                     f'{U}/2026{d} WH 固定/cellpose_masks/{c}_raw16bit'))
for c in ['THz_Down', 'THz_Up', 'Cont_Down', 'Cont_Up', 'Jasp_Down', 'Jasp_Up']:
    SETS.append(('Exp4 (1022)', c, ('stack', f'wh6/stacks_tiles/{c}_raw16bit.tif'), f'wh6/cellpose_masks/{c}_raw16bit'))
rows = []
for exp, img, src, mstem in SETS:
    if src[0] == 'stack': a = tifffile.imread(src[1]); HO, PH = a[0].astype(np.float32), a[1].astype(np.float32)
    else: HO = tifffile.imread(src[1]).astype(np.float32); PH = tifffile.imread(src[2]).astype(np.float32)
    cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32); nuc = tifffile.imread(mstem + '_cp_nuclei.tif').astype(np.int32)
    H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1])
    HO, PH, cell, nuc = HO[:H, :W], PH[:H, :W], cell[:H, :W], nuc[:H, :W]
    valid = ~((HO == 0) & (PH == 0)); valid = morphology.binary_erosion(valid, morphology.disk(5))
    lo, hi = np.percentile(PH[valid], [1, 99.9]); G = np.clip((PH - lo) / (hi - lo + 1e-6), 0, 1) * 255
    sheet = sheet_mask(G, valid) | (cell > 0)
    lab, _ = ndi.label((~sheet) & valid); s = np.bincount(lab.ravel()); s[0] = 0; wound = lab == s.argmax()
    d = ndi.distance_transform_edt(~wound) * PX
    interior = sheet & (d > 30) & valid & (ndi.distance_transform_edt(valid) * PX > 30)
    # nuclei with centroid in the interior
    props = measure.regionprops(nuc)
    cen = np.array([p.centroid for p in props]); ids = np.array([p.label for p in props])
    inside = interior[cen[:, 0].astype(int), cen[:, 1].astype(int)]
    n_in = inside.sum(); A_in = interior.sum() * PX ** 2 / 1e6
    # Voronoi territories of nuclei restricted to the sheet
    vor = segmentation.expand_labels(nuc, distance=200) * sheet
    vor_area = np.bincount(vor.ravel(), minlength=nuc.max() + 1) * PX ** 2
    # cell mask matched to each nucleus (largest overlap)
    ov = pd.DataFrame(dict(n=nuc[(nuc > 0) & (cell > 0)], c=cell[(nuc > 0) & (cell > 0)])).value_counts().reset_index(name='k').sort_values('k', ascending=False).drop_duplicates('n')
    cmap = dict(zip(ov.n, ov.c)); carea = np.bincount(cell.ravel()) * PX ** 2
    cov = [carea[cmap[i]] / vor_area[i] for i in ids[inside] if i in cmap and vor_area[i] > 0]
    has_cell = np.mean([i in cmap for i in ids[inside]])
    # phalloidin as Cellpose saw it: whole-canvas 1 / 99.5 percentile normalisation (wh_cellpose.norm)
    plo, phi = np.percentile(PH, [1, 99.5]); Pn = np.clip((PH - plo) / (phi - plo + 1e-6), 0, 1)
    bnd = segmentation.find_boundaries(vor, mode='inner') & interior & (nuc == 0)
    bnd = morphology.binary_dilation(bnd, morphology.disk(1)) & interior & (nuc == 0)
    cyt = interior & (nuc == 0) & ~morphology.binary_dilation(bnd, morphology.disk(4))
    rows.append(dict(experiment=exp, image=img, nuclei_per_mm2=n_in / A_in, territory_um2_median=float(np.median(vor_area[ids[inside]])),
                     mask_cover_interior=float((cell[interior] > 0).mean()), nuclei_with_cell_mask=float(has_cell),
                     cell_over_territory_median=float(np.median(cov)) if cov else np.nan,
                     cellmask_area_um2_median=float(np.median([carea[cmap[i]] for i in ids[inside] if i in cmap])) if cmap else np.nan,
                     PH_norm_cyto_median=float(np.median(Pn[cyt])), PH_norm_border_median=float(np.median(Pn[bnd])),
                     border_over_cyto=float(np.median(PH[bnd]) - plo) / (float(np.median(PH[cyt])) - plo + 1e-6),
                     PH_p995_over_cyto=float((phi - plo) / (np.median(PH[cyt]) - plo + 1e-6)),
                     nuc_area_um2_median=float(np.median([p.area for p in props]) * PX ** 2)))
    print(rows[-1], flush=True)
D = pd.DataFrame(rows); D.to_csv(sys.argv[1], index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(D.round(3).to_string())
print(D.groupby('experiment').mean(numeric_only=True).round(3).to_string())
