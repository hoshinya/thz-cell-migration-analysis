"""
Where along the wound-normal axis does the edge-parallel F-actin sit?  Distance-resolved profiles from the free (wound-facing) edge.
For every pixel: d = distance to the wound (20x: wound background; 60x: free-edge line), local edge normal = gradient of the smoothed
distance map, fibre orientation from the structure tensor; Delta = angle between fibre and edge tangent (0 = parallel to edge,
90 = perpendicular / pointing into the wound).  Per distance band: area, mean F-actin (background-subtracted raw counts),
fibre-skeleton length, parallel (Delta < 30 deg) and perpendicular (Delta > 60 deg) skeleton length, mean cos(2 Delta) over skeleton pixels.
20x: per edge cell (Cellpose mask, nucleus excluded), raw-tile mosaic for intensity, stitched stack + branch_analysis skeleton for fibres,
     plus an 'outside' zone (-2..0 um, wound pixels nearest to the cell) for actin the mask may have missed.
60x: per 50-um bin along the edge, sheet within 0-30 um of the free edge (masks from filopodia_analysis, skeleton from branch_analysis).
Usage: python wh_edgeprofile.py 20x <raw mosaic dir> <stitched dir> <mask dir> <out>   |   python wh_edgeprofile.py 60x <x60_raw dir> <out>
"""
import os, sys, glob, numpy as np, pandas as pd, tifffile, warnings
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wh_polarity import load_image, load_external_masks, match_nuclei_to_cells, canonical_name, sheet_mask, PX
BANDS20 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 10), (10, 15), (15, 20), (20, 30)]
BANDS60 = [(0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 10), (10, 15), (15, 20), (20, 30)]

def fibre_angle(I, s_smooth, s_int):
    """orientation of the dominant intensity gradient, angle from the row axis toward the column axis, in (-pi/2, pi/2]"""
    Is = filters.gaussian(I, s_smooth, preserve_range=True)
    Iy = ndi.sobel(Is, axis=0); Ix = ndi.sobel(Is, axis=1)
    Jyy = filters.gaussian(Iy * Iy, s_int); Jxx = filters.gaussian(Ix * Ix, s_int); Jyx = filters.gaussian(Iy * Ix, s_int)
    psi = 0.5 * np.arctan2(2 * Jyx, Jyy - Jxx)
    coh = np.sqrt((Jyy - Jxx) ** 2 + 4 * Jyx ** 2) / (Jyy + Jxx + 1e-12)
    return psi, coh

def delta_to_edge(psi, d, s_d):
    """angle (0..90 deg) between the fibre direction and the local edge tangent. fibre direction = psi + 90 (perp. to gradient);
    edge normal angle beta from the gradient of the smoothed distance map. fibre || edge  <=>  psi == beta."""
    ds = filters.gaussian(d, s_d, preserve_range=True)
    gy = ndi.sobel(ds, axis=0); gx = ndi.sobel(ds, axis=1)
    beta = np.arctan2(gx, gy)
    dlt = np.abs((psi - beta + np.pi / 2) % np.pi - np.pi / 2)   # fold to 0..pi/2
    return np.degrees(dlt), beta

def band_rows(dm, bands, sel, A, sk, dlt, px, extra):
    rows = []
    for lo, hi in bands:
        b = sel & (dm >= lo) & (dm < hi); area = float(b.sum() * px ** 2)
        if area < 2 * px ** 2 * 10: continue
        s = sk & b; n = int(s.sum()); dd = dlt[s]
        rows.append(dict(**extra, band_lo=lo, band_hi=hi, area_um2=area, actin_mean=float(A[b].mean()),
                         skeleton_um=n * px, par_um=float((dd < 30).sum() * px), perp_um=float((dd > 60).sum() * px),
                         cos2d_mean=float(np.cos(2 * np.radians(dd)).mean()) if n else np.nan, n_skel_px=n))
    return rows

def mode20(raw_dir, st_dir, mask_dir, out):
    rows = []
    for path in sorted(glob.glob(os.path.join(glob.escape(raw_dir), '*_raw*.tif'))):
        if path.endswith('_tileid.tif') or 'zlib' in path: continue
        fname = os.path.basename(path)[:-4]; name, cond, side = canonical_name(fname)
        R, G, rgb, valid, (raw_n, raw_a) = load_image(path); valid = morphology.binary_erosion(valid, morphology.disk(5))
        nuc_e, cell_e = load_external_masks(mask_dir, fname); nuc, cell, _ = match_nuclei_to_cells(nuc_e, cell_e); cell[~valid] = 0; nuc[~valid] = 0
        fg = (cell > 0) | sheet_mask(G, valid)
        bg_all = measure.label((~fg) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; bg = bg_all == sizes.argmax()
        A = raw_a.astype(np.float32) - float(np.median(raw_a[bg]))
        St = tifffile.imread(os.path.join(st_dir, fname + '.tif'))[1].astype(np.float32)
        sk = np.load(os.path.join(st_dir, 'branch_analysis', f'{name}_junctions.npz'))['skel']
        d = ndi.distance_transform_edt(~bg); dm = d * PX
        psi, coh = fibre_angle(np.log1p(np.clip(St - np.median(St[bg]), 0, None)), 1.0, 3.0)
        dlt, beta = delta_to_edge(psi, d, 8.0)
        _, idx = ndi.distance_transform_edt(cell == 0, return_indices=True); owner = cell[idx[0], idx[1]]
        bgd = morphology.dilation(bg, morphology.disk(2))
        border = np.zeros(cell.shape, bool); border[:2] = border[-2:] = True; border[:, :2] = border[:, -2:] = True
        cm = pd.read_csv(os.path.join(raw_dir, 'polarity_analysis_cellpose', 'cell_measurements.csv'))
        for p in measure.regionprops(cell):
            m = cell == p.label
            if not (nuc == p.label).any() or not (bgd & m).any(): continue          # edge cells only
            tb = bool((m & (border | ~valid)).any())
            y0, x0, y1, x1 = p.bbox; pad = 12; y0, x0 = max(y0 - pad, 0), max(x0 - pad, 0); y1, x1 = min(y1 + pad, cell.shape[0]), min(x1 + pad, cell.shape[1])
            sl = (slice(y0, y1), slice(x0, x1))
            cyto = m[sl] & (nuc[sl] == 0)
            extra = dict(image=name, condition=cond, side=side, label=p.label, touches_border=tb, cell_area_um2=p.area * PX ** 2,
                         cell_actin_mean=float(A[sl][cyto].mean()), free_edge_um=float((bgd[sl] & m[sl]).sum() * PX))
            rows += band_rows(dm[sl], BANDS20, cyto, A[sl], sk[sl], dlt[sl], PX, extra)
            outside = bg[sl] & (owner[sl] == p.label) & (ndi.distance_transform_edt(~m[sl]) * PX <= 2)
            if outside.sum() > 10:
                rows.append(dict(**extra, band_lo=-2, band_hi=0, area_um2=float(outside.sum() * PX ** 2), actin_mean=float(A[sl][outside].mean()),
                                 skeleton_um=0.0, par_um=0.0, perp_um=0.0, cos2d_mean=np.nan, n_skel_px=0))
        np.savez_compressed(os.path.join(out, f'{name}_edgeprof.npz'), delta=dlt.astype(np.float16), dist_um=dm.astype(np.float16))
        print(name, 'done', flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'edge_profile20_cells.csv'), index=False, float_format='%.5g'); print('saved', df.label.nunique(), 'cells')

def mode60(src, out, PX60=0.275 * 20 / 60):
    rows = []
    for path in sorted(glob.glob(os.path.join(glob.escape(src), '*_60x.tif'))):
        name = os.path.basename(path)[:-4]; _, cond, side = canonical_name(name)
        A0 = tifffile.imread(path).astype(np.float32)
        z = np.load(os.path.join(src, 'filopodia_analysis', f'{name}_filo.npz')); sheet, wound, edge = z['sheet'], z['wound'], z['edge']
        bgmed = float(np.median(A0[wound])); A = A0 - bgmed
        sk = np.load(os.path.join(src, 'branch_analysis', f'{name}_junctions.npz'))['skel']
        # distance to the free edge, signed: positive into the sheet
        d = ndi.distance_transform_edt(~edge); dm = d * PX60
        psi, coh = fibre_angle(np.log1p(np.clip(A, 0, None)), 2.0, 6.0)
        # normal from the distance-to-wound map (monotone across the edge); wound side = 0
        dw = ndi.distance_transform_edt(~wound)
        dlt, beta = delta_to_edge(psi, dw, 20.0)
        ey, ex = np.where(edge); bins_e = np.floor(ex * PX60 / 50).astype(int)
        for b in np.unique(bins_e):
            x0, x1 = int(b * 50 / PX60), int((b + 1) * 50 / PX60); sl = (slice(None), slice(x0, x1))
            if (edge[sl].sum() * PX60) < 20: continue
            extra = dict(image=name, condition=cond, side=side, bin=int(b), wound_bg=bgmed, edge_len_um=float(edge[sl].sum() * PX60))
            rows += band_rows(dm[sl], BANDS60, sheet[sl], A[sl], sk[sl], dlt[sl], PX60, extra)
            # outside zone: wound pixels within 2 um of the edge
            outside = wound[sl] & (dm[sl] <= 2)
            if outside.sum() > 50:
                rows.append(dict(**extra, band_lo=-2, band_hi=0, area_um2=float(outside.sum() * PX60 ** 2), actin_mean=float(A[sl][outside].mean()),
                                 skeleton_um=0.0, par_um=0.0, perp_um=0.0, cos2d_mean=np.nan, n_skel_px=0))
        np.savez_compressed(os.path.join(out, f'{name}_edgeprof.npz'), delta=dlt.astype(np.float16), dist_um=dm.astype(np.float16))
        print(name, 'done', flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'edge_profile60_bins.csv'), index=False, float_format='%.5g'); print('saved', len(df), 'rows')

if __name__ == '__main__':
    if sys.argv[1] == '20x':
        raw_dir, st_dir, mask_dir, out = sys.argv[2:6]; os.makedirs(out, exist_ok=True); mode20(raw_dir, st_dir, mask_dir, out)
    else:
        src, out = sys.argv[2:4]; os.makedirs(out, exist_ok=True); mode60(src, out)
