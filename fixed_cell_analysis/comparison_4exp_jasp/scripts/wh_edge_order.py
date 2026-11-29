"""Does the fig8 alignment / order change of edge cells come from the margin (<= 3 um from the wound) or from the interior?
Per edge cell (20x): ridge-weighted alignment to the migration axis (as fig8: cos 2theta, -1 = parallel to the wound edge),
order parameter |<e^{2i theta}>|, computed for all skeleton pixels, for the margin only and for the interior only; plus the
(weighted) share of the skeleton that lies in the margin.  Usage: python wh_edge_order.py <raw dir> <stitched dir> <mask dir> <edgeprof dir> <out csv>"""
import os, sys, glob, numpy as np, pandas as pd, tifffile, warnings
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wh_polarity import load_image, load_external_masks, match_nuclei_to_cells, canonical_name, sheet_mask, PX
from wh_edgeprofile import fibre_angle
raw_dir, st_dir, mask_dir, ep_dir, out_csv = sys.argv[1:6]; MARGIN = 3.0
rows = []
for path in sorted(glob.glob(os.path.join(glob.escape(raw_dir), '*_raw*.tif'))):
    if path.endswith('_tileid.tif') or 'zlib' in path: continue
    fname = os.path.basename(path)[:-4]; name, cond, side = canonical_name(fname)
    R, G, rgb, valid, (raw_n, raw_a) = load_image(path); valid = morphology.binary_erosion(valid, morphology.disk(5))
    nuc_e, cell_e = load_external_masks(mask_dir, fname); nuc, cell, _ = match_nuclei_to_cells(nuc_e, cell_e); cell[~valid] = 0; nuc[~valid] = 0
    fg = (cell > 0) | sheet_mask(G, valid)
    bg_all = measure.label((~fg) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; bg = bg_all == sizes.argmax()
    St = tifffile.imread(os.path.join(st_dir, fname + '.tif'))[1].astype(np.float32); A = np.clip(St - float(np.median(St[bg])), 0, None)
    ridge = filters.sato(filters.gaussian(A, 0.7, preserve_range=True), sigmas=[1.5, 2.0, 2.5], black_ridges=False)
    sk = np.load(os.path.join(st_dir, 'branch_analysis', f'{name}_junctions.npz'))['skel']
    e = np.load(os.path.join(ep_dir, f'{name}_edgeprof.npz')); dlt, dm = e['delta'].astype(np.float32), e['dist_um'].astype(np.float32)
    psi, _ = fibre_angle(np.log1p(A), 1.0, 3.0); c2mig = -np.cos(2 * psi); s2mig = -np.sin(2 * psi)   # fibre angle = psi + 90 deg w.r.t. the row (migration) axis
    bgd = morphology.dilation(bg, morphology.disk(2))
    border = np.zeros(cell.shape, bool); border[:2] = border[-2:] = True; border[:, :2] = border[:, -2:] = True
    for p in measure.regionprops(cell):
        m = cell == p.label
        if not (nuc == p.label).any() or not (bgd & m).any() or (m & (border | ~valid)).any(): continue
        s = sk & m
        if s.sum() < 20: continue
        w = ridge[s]; c2, s2, d, dl = c2mig[s], s2mig[s], dm[s], dlt[s]
        def stats_for(sel, tag):
            if sel.sum() < 10: return {f'align_{tag}': np.nan, f'order_{tag}': np.nan, f'cos2d_{tag}': np.nan, f'n_{tag}': int(sel.sum())}
            ww = w[sel]; a = np.sum(ww * c2[sel]) / ww.sum(); b = np.sum(ww * s2[sel]) / ww.sum()
            return {f'align_{tag}': float(a), f'order_{tag}': float(np.hypot(a, b)), f'cos2d_{tag}': float(np.cos(2 * np.radians(dl[sel])).mean()), f'n_{tag}': int(sel.sum())}
        r = dict(image=name, condition=cond, side=side, label=p.label, area_um2=p.area * PX ** 2, skeleton_um=float(s.sum() * PX),
                 frac_skel_margin=float((d <= MARGIN).mean()), frac_w_margin=float(w[d <= MARGIN].sum() / w.sum()))
        r.update(stats_for(np.ones(len(w), bool), 'all')); r.update(stats_for(d <= MARGIN, 'margin')); r.update(stats_for(d > MARGIN, 'inner')); r.update(stats_for(d > 10, 'deep'))
        rows.append(r)
    print(name, len(rows), flush=True)
pd.DataFrame(rows).to_csv(out_csv, index=False, float_format='%.5g')
