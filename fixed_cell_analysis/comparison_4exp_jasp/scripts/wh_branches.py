"""
Junctions (branch / crossing points) of the F-actin fibre skeleton.
20x mode (per cell): same fibre detection as wh_fibers.py (Sato ridge sigma 1.5-2.5 px on the stitched stack, threshold = far-wound
  median + 5 MAD, > 1.5x local median, cytoplasm = cell eroded 3 px minus nucleus), skeletonise, remove spurs < PRUNE px,
  then junction = cluster of skeleton pixels with >= 3 skeleton neighbours; degree = number of skeleton branches leaving the cluster
  (3 = Y-type branch/merge, >= 4 = X-type crossing). Per cell: counts, per 100 um skeleton, per 100 um^2 cytoplasm, Y fraction,
  mean inter-junction segment length.
60x mode (per 50-um edge bin, no cell masks): sheet/wound masks from the wh_filopodia npz; fibres in the sheet within 0-20 um and
  20-60 um of the free edge (Sato sigma 2-4 px = 0.18-0.37 um); junction density per 100 um^2 and per 100 um skeleton.
In a widefield 2-D projection a junction cannot be attributed to a molecular branch (Arp2/3, ~70 deg, tens of nm) - it is where two
resolved bundles meet or cross. The X/Y split is the only handle on that.
Usage: python wh_branches.py 20x <stack dir> <mask dir> <out dir>   |   python wh_branches.py 60x <x60_raw dir> <out dir>
"""
import os, sys, glob, json, numpy as np, pandas as pd, tifffile, warnings
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wh_polarity import load_image, load_external_masks, match_nuclei_to_cells, canonical_name, sheet_mask, PX
K8 = np.ones((3, 3), np.uint8)

def prune(sk, n):
    """remove end-point pixels n times (spurs shorter than n px disappear; long branches lose n px at their free ends)"""
    sk = sk.copy()
    for _ in range(n):
        nb = ndi.convolve(sk.astype(np.uint8), K8, mode='constant') - sk.astype(np.uint8)
        sk &= ~(nb <= 1)
    return sk

def junctions(sk):
    """junction clusters and their degree. returns (label image of junction clusters, DataFrame[label, y, x, degree])"""
    nb = ndi.convolve(sk.astype(np.uint8), K8, mode='constant') - sk.astype(np.uint8)
    cand = sk & (nb >= 3)
    lab = measure.label(cand, connectivity=2)
    rows = []
    for p in measure.regionprops(lab):
        y0, x0, y1, x1 = p.bbox; y0, x0 = max(y0 - 2, 0), max(x0 - 2, 0); y1, x1 = min(y1 + 2, sk.shape[0]), min(x1 + 2, sk.shape[1])
        c = lab[y0:y1, x0:x1] == p.label
        ring = ndi.binary_dilation(c, K8) & ~c & sk[y0:y1, x0:x1]
        deg = measure.label(ring, connectivity=2).max()
        rows.append(dict(label=p.label, y=p.centroid[0], x=p.centroid[1], degree=int(deg)))
    J = pd.DataFrame(rows)
    if len(J):
        drop = J[J.degree < 3].label.values; lab[np.isin(lab, drop)] = 0; J = J[J.degree >= 3].reset_index(drop=True)   # not a real junction (skeleton kink)
    return lab, J

def fibre_skeleton(A, region, noise_mask, sigmas, min_obj, prune_px):
    As = filters.gaussian(A, 0.7, preserve_range=True)
    ridge = filters.sato(As, sigmas=sigmas, black_ridges=False)
    noise = ridge[noise_mask]
    thr = float(np.median(noise) + 5 * 1.4826 * np.median(np.abs(noise - np.median(noise))))
    fib = (ridge > thr) & (ridge > 1.5 * ndi.median_filter(ridge, size=25)) & region
    fib = morphology.remove_small_objects(fib, min_obj)
    sk = prune(morphology.skeletonize(fib), prune_px)
    return sk, thr

def mode20(src, mask_dir, out):
    rows = []; jrows = []
    for path in sorted(glob.glob(os.path.join(glob.escape(src), '*_raw*.tif'))):
        if path.endswith('_tileid.tif') or 'zlib' in path: continue
        fname = os.path.basename(path)[:-4]; name, cond, side = canonical_name(fname)
        R, G, rgb, valid, (raw_n, raw_a) = load_image(path); valid = morphology.binary_erosion(valid, morphology.disk(5))
        nuc_e, cell_e = load_external_masks(mask_dir, fname); nuc, cell, _ = match_nuclei_to_cells(nuc_e, cell_e); cell[~valid] = 0; nuc[~valid] = 0
        fg = (cell > 0) | sheet_mask(G, valid)
        bg_all = measure.label((~fg) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; bg = bg_all == sizes.argmax()
        A = np.clip(raw_a.astype(np.float32) - float(np.median(raw_a[bg])), 0, None)
        cyto = morphology.erosion(cell > 0, morphology.disk(3)) & (nuc == 0)
        sk, thr = fibre_skeleton(A, cyto, bg & ~morphology.dilation(fg, morphology.disk(10)), [1.5, 2.0, 2.5], 12, 4)
        jl, J = junctions(sk)
        J['cell'] = cell[np.round(J.y).astype(int), np.round(J.x).astype(int)] if len(J) else []
        seg = measure.label(sk & (jl == 0), connectivity=2); seg_len = np.bincount(seg.ravel())[1:]
        seg_cell = ndi.maximum(cell, seg, np.arange(1, seg.max() + 1)) if seg.max() else np.array([])
        border = np.zeros(cell.shape, bool); border[:2] = border[-2:] = True; border[:, :2] = border[:, -2:] = True
        bgd = morphology.dilation(bg, morphology.disk(2))
        for p in measure.regionprops(cell):
            m = cell == p.label
            if not (nuc == p.label).any(): continue
            jc = J[J.cell == p.label] if len(J) else J
            L = float((sk & m).sum() * PX); area_c = float((cyto & m).sum() * PX ** 2)
            sl = seg_len[seg_cell == p.label] * PX if len(seg_cell) else np.array([])
            rows.append(dict(image=name, condition=cond, side=side, label=p.label, touches_border=bool((m & (border | ~valid)).any()), leading_edge=bool((bgd & m).any()),
                             area_um2=p.area * PX ** 2, skeleton_um=L, n_junctions=int(len(jc)), n_Y=int((jc.degree == 3).sum()) if len(jc) else 0, n_X=int((jc.degree >= 4).sum()) if len(jc) else 0,
                             junctions_per_100um=len(jc) / L * 100 if L > 5 else np.nan, junctions_per_100um2=len(jc) / area_c * 100 if area_c > 0 else np.nan,
                             Y_fraction=float((jc.degree == 3).mean()) if len(jc) >= 3 else np.nan, segment_len_mean_um=float(sl.mean()) if len(sl) else np.nan,
                             n_segments=int(len(sl))))
        J['image'] = name; J['condition'] = cond; jrows.append(J)
        print(f'{name}: thr={thr:.3f} junctions={len(J)} Y={(J.degree == 3).sum()} X={(J.degree >= 4).sum()}', flush=True)
        np.savez_compressed(os.path.join(out, f'{name}_junctions.npz'), skel=sk, junction_labels=jl)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'branch_cells.csv'), index=False, float_format='%.5g')
    pd.concat(jrows).to_csv(os.path.join(out, 'junctions.csv'), index=False, float_format='%.4g'); print('saved', len(df), 'cells')

def mode60(src, out, PX60=0.275 * 20 / 60):
    rows = []
    for path in sorted(glob.glob(os.path.join(glob.escape(src), '*_60x.tif'))):
        name = os.path.basename(path)[:-4]; _, cond, side = canonical_name(name)
        A0 = tifffile.imread(path).astype(np.float32)
        z = np.load(os.path.join(src, 'filopodia_analysis', f'{name}_filo.npz')); sheet, wound, edge = z['sheet'], z['wound'], z['edge']
        A = np.clip(A0 - float(np.median(A0[wound])), 0, None)
        d_edge = ndi.distance_transform_edt(~edge)
        bands = {'0-20um': sheet & (d_edge <= 20 / PX60), '20-60um': sheet & (d_edge > 20 / PX60) & (d_edge <= 60 / PX60)}
        region = bands['0-20um'] | bands['20-60um']
        far = wound & (d_edge > 25 / PX60)
        sk, thr = fibre_skeleton(A, region, far, [2.0, 3.0, 4.0], 30, 6)
        jl, J = junctions(sk)
        # bins along the edge (x), 50 um
        ey, ex = np.where(edge); bins_e = np.floor(ex * PX60 / 50).astype(int)
        for bname, bm in bands.items():
            for b in np.unique(bins_e):
                x0, x1 = int(b * 50 / PX60), int((b + 1) * 50 / PX60)
                sel = bm[:, x0:x1]; area = float(sel.sum() * PX60 ** 2)
                if area < 200: continue
                skb = sk[:, x0:x1] & sel; L = float(skb.sum() * PX60)
                jb = J[(J.x >= x0) & (J.x < x1)] if len(J) else J
                jb = jb[bm[np.round(jb.y).astype(int), np.round(jb.x).astype(int)]] if len(jb) else jb
                rows.append(dict(image=name, condition=cond, side=side, band=bname, bin=int(b), sheet_area_um2=area, skeleton_um=L, n_junctions=int(len(jb)),
                                 n_Y=int((jb.degree == 3).sum()) if len(jb) else 0, n_X=int((jb.degree >= 4).sum()) if len(jb) else 0,
                                 junctions_per_100um2=len(jb) / area * 100, junctions_per_100um=len(jb) / L * 100 if L > 5 else np.nan,
                                 skeleton_per_area=L / area, Y_fraction=float((jb.degree == 3).mean()) if len(jb) >= 3 else np.nan))
        print(f'{name}: thr={thr:.3f} junctions={len(J)} Y={(J.degree == 3).sum()} X={(J.degree >= 4).sum()}', flush=True)
        np.savez_compressed(os.path.join(out, f'{name}_junctions.npz'), skel=sk, junction_labels=jl)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'branch_bins60.csv'), index=False, float_format='%.5g'); print('saved', len(rows), 'bins')

if __name__ == '__main__':
    if sys.argv[1] == '20x':
        src, mask_dir, out = sys.argv[2:5]; os.makedirs(out, exist_ok=True); mode20(src, mask_dir, out)
    else:
        src, out = sys.argv[2:4]; os.makedirs(out, exist_ok=True); mode60(src, out)
