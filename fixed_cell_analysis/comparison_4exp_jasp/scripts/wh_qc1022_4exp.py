"""QC: Cellpose outlines over the phalloidin image for the six 1022 images (crop around the wound edge). Usage: python wh_qc1022.py <out>"""
import os, sys, numpy as np, tifffile, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage import segmentation, exposure
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
cm = pd.read_csv('wh6/stacks_tiles/polarity_analysis_cellpose/cell_measurements.csv')
fig, axes = plt.subplots(2, 3, figsize=(21, 14))
for ax, (c, s) in zip(axes.T.ravel(), [(c, s) for c in ['Cont', 'THz', 'Jasp'] for s in ['Up', 'Down']]):
    st = tifffile.imread(f'wh6/stacks_tiles/{c}_{s}_raw16bit.tif'); PH = st[1].astype(np.float32); HO = st[0].astype(np.float32)
    cell = tifffile.imread(f'wh6/cellpose_masks/{c}_{s}_raw16bit_cp_cells.tif')
    # crop: 1500 x 1500 px centred on the middle column, with the edge cells (leading_edge) in view
    g = cm[(cm.source_file == f'{c}_{s}_raw16bit') & cm.leading_edge]
    cy, cx = int(np.median(g.cy_px)), int(PH.shape[1] // 2)
    y0 = max(cy - 750, 0); x0 = max(cx - 750, 0); sl = (slice(y0, y0 + 1500), slice(x0, x0 + 1500))
    p = PH[sl]; h = HO[sl]; m = cell[sl]
    lo, hi = np.percentile(p[p > 0], [1, 99.7]); pn = np.clip((p - lo) / (hi - lo), 0, 1)
    lo, hi = np.percentile(h[h > 0], [1, 99.7]); hn = np.clip((h - lo) / (hi - lo), 0, 1)
    rgb = np.dstack([pn, pn * 0.9 + hn * 0.3, hn])
    rgb = segmentation.mark_boundaries(rgb, m, color=(1, 1, 0), mode='inner')
    ax.imshow(rgb); ax.set_title(f'{c} {s}: {len(cm[cm.source_file == f"{c}_{s}_raw16bit"])} cells, edge {len(g)}; crop {1500 * 0.275:.0f} µm', fontsize=11); ax.axis('off')
fig.suptitle('20261022 QC: phalloidin (grey/orange) + Hoechst (blue), Cellpose cell outlines (yellow); raw-tile mosaics', fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(out, 'qc1022_cellpose_overlay.png'), dpi=80); plt.close(fig)
# whole-image thumbnails of PH (same display range for all 6) for staining comparison
fig, axes = plt.subplots(6, 1, figsize=(22, 20))
for ax, (c, s) in zip(axes, [(c, s) for c in ['Cont', 'THz', 'Jasp'] for s in ['Up', 'Down']]):
    PH = tifffile.imread(f'wh6/stacks_tiles/{c}_{s}_raw16bit.tif')[1][::4, ::4].astype(np.float32)
    ax.imshow(PH, cmap='gray', vmin=250, vmax=3500); ax.set_title(f'{c} {s}  (phalloidin, display 250–3500 counts, same for all)', fontsize=10, loc='left'); ax.axis('off')
fig.tight_layout(); fig.savefig(os.path.join(out, 'qc1022_phalloidin_thumbnails.png'), dpi=70); plt.close(fig)
print('ok')
