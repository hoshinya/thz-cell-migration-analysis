"""Per cell: phalloidin-channel signal inside the nucleus vs cytoplasm (bleed-through check) and Hoechst in cytoplasm vs nucleus.
Raw-tile stacks, per-image background. Output: channel_crosscheck_cells.csv. Usage: python wh_crosscheck.py <out_dir>"""
import numpy as np, pandas as pd, tifffile, glob, os, sys
from scipy import ndimage as ndi
out = sys.argv[1]; rows = []
for exp, sdir in [('1022', 'wh6/stacks_tiles')]:
    cm_all = pd.read_csv(f'{sdir}/polarity_analysis_cellpose/cell_measurements.csv')
    for f in sorted(glob.glob(f'{sdir}/*_raw*.tif')):
        if f.endswith('_tileid.tif') or 'zlib' in f: continue
        name = os.path.basename(f)[:-4]; cm = cm_all[cm_all.source_file == name]
        if not len(cm): continue
        img = cm.image.iloc[0]
        st = tifffile.imread(f).astype(np.float32); HO, PH = st[0], st[1]
        lab = np.load(f'{sdir}/polarity_analysis_cellpose/{img}_labels.npz'); nuc, cell = lab['nuc'], lab['cell']
        P = PH - cm.background_actin.iloc[0]; H = HO - cm.background_hoechst.iloc[0]
        cyto = (cell > 0) & (nuc == 0); idx = np.arange(1, cell.max() + 1)
        d = pd.DataFrame(dict(label=idx, ph_nuc=ndi.mean(P, nuc, idx), ph_cyto=ndi.mean(P, np.where(cyto, cell, 0), idx), ho_nuc=ndi.mean(H, nuc, idx), ho_cyto=ndi.mean(H, np.where(cyto, cell, 0), idx)))
        d = d.merge(cm[['label', 'condition', 'leading_edge', 'touches_border']], on='label'); d = d[~d.touches_border]; d['exp'] = exp; d['image'] = img; rows.append(d)
D = pd.concat([pd.read_csv('wh2/compare3/channel_crosscheck_cells.csv').assign(exp=lambda d: d.exp.astype(str).str.zfill(4))] + rows); D['ph_nuc_over_cyto'] = D.ph_nuc / D.ph_cyto; D['ho_cyto_over_nuc'] = D.ho_cyto / D.ho_nuc
D.to_csv(os.path.join(out, 'channel_crosscheck_cells.csv'), index=False)
pd.set_option('display.width', 250); print(D.groupby(['exp', 'condition']).agg(n=('label', 'size'), PH_nuc=('ph_nuc', 'median'), PH_cyto=('ph_cyto', 'median'), PH_nuc_over_cyto=('ph_nuc_over_cyto', 'median'), HO_nuc=('ho_nuc', 'median'), HO_cyto=('ho_cyto', 'median')).round(3).to_string())
