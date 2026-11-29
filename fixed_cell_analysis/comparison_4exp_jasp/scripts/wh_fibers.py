"""
F-actin fine-structure metrics per cell (pilot): stress-fibre density / orientation / anisotropy, actin puncta, free-edge protrusions.
Input: raw 2-channel stacks (raw_stacks/*_raw.tif) + Cellpose masks; reuses wh_polarity.py loaders.
Usage: python wh_fibers.py raw_stacks cellpose_masks
"""
import os, sys, glob, numpy as np, pandas as pd, tifffile, warnings
from scipy import ndimage as ndi
from skimage import filters, morphology, measure, feature, segmentation
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wh_polarity import load_image, load_external_masks, match_nuclei_to_cells, canonical_name, sheet_mask, PX

def analyse(path, mask_dir, outdir):
    fname = os.path.basename(path)[:-4]
    name, cond, side = canonical_name(fname)
    mdir = +1 if side == 'Up' else -1
    R, G, rgb, valid, (raw_n, raw_a) = load_image(path)
    valid = morphology.binary_erosion(valid, morphology.disk(5))
    nuc_e, cell_e = load_external_masks(mask_dir, fname)
    nuc, cell, _ = match_nuclei_to_cells(nuc_e, cell_e)
    cell[~valid] = 0; nuc[~valid] = 0
    fg = (cell > 0) | sheet_mask(G, valid)                                 # Otsu-based sheet mask (same as wh_polarity)
    bg_all = measure.label((~fg) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0
    bg = bg_all == sizes.argmax() if bg_all.max() else np.zeros_like(fg)
    A = raw_a.astype(np.float32) - float(np.median(raw_a[bg]))          # background-subtracted actin
    A = np.clip(A, 0, None)
    # --- 1. fibres: multi-scale ridge filter on the linear image (sigma 1.5-2.5 px ~ 0.4-0.7 um, fibre width after PSF blur);
    #        threshold from the noise in the cell-free wound region (median + 5 MAD); the outer 3 px (cortex) are excluded
    As = filters.gaussian(A, 0.7, preserve_range=True)
    ridge = filters.sato(As, sigmas=[1.5, 2.0, 2.5], black_ridges=False)
    cyto = morphology.erosion(cell > 0, morphology.disk(3)) & (nuc == 0)
    inside = (cell > 0) & (nuc == 0)
    noise = ridge[bg & ~morphology.dilation(fg, morphology.disk(10))]
    # robust (median + 5 MAD): the plain SD is inflated by hot pixels and stitching seams and varied 3x between images
    thr = float(np.median(noise) + 5 * 1.4826 * np.median(np.abs(noise - np.median(noise)))) if noise.size > 1000 else float(np.percentile(ridge[cyto], 90))
    thr_sd = float(noise.mean() + 5 * noise.std()) if noise.size > 1000 else np.nan
    # also require the ridge to stand out locally: > 1.5x the local median response (removes flat haze)
    local_med = ndi.median_filter(ridge, size=25)
    fib = (ridge > thr) & (ridge > 1.5 * local_med) & cyto
    fib = morphology.remove_small_objects(fib, 12)
    skel = morphology.skeletonize(fib)
    # drop skeleton fragments shorter than 1.5 um (6 px)
    seg0 = measure.label(skel, connectivity=2); cnt = np.bincount(seg0.ravel()); keep = cnt >= 6; keep[0] = False
    skel = keep[seg0]
    Alog = np.log1p(A)
    # --- 2. orientation: structure tensor on the smoothed actin image; theta relative to the migration axis (rows)
    Axx, Axy, Ayy = feature.structure_tensor(filters.gaussian(Alog, 1.0), sigma=3.0, order='rc')
    # orientation of the dominant gradient; fibre direction is perpendicular -> use eigenvector of the smaller eigenvalue
    theta = 0.5 * np.arctan2(2 * Axy, Axx - Ayy)          # gradient orientation (rc frame), fibre orientation = theta + pi/2
    fib_theta = theta + np.pi / 2                          # angle of the fibre w.r.t. the row (migration) axis
    coh = np.sqrt((Axx - Ayy) ** 2 + 4 * Axy ** 2) / (Axx + Ayy + 1e-9)   # coherency 0..1
    # --- 3. puncta: LoG blobs 0.4-0.7 um
    log1 = -ndi.gaussian_laplace(A, 1.5) * 1.5 ** 2
    log2 = -ndi.gaussian_laplace(A, 2.2) * 2.2 ** 2
    dog = np.maximum(log1, log2)
    pk = feature.peak_local_max(dog, min_distance=3, threshold_abs=np.percentile(dog[inside], 99.0), labels=(inside).astype(int), exclude_border=False)
    punct = np.zeros(A.shape, bool); punct[tuple(pk.T)] = True
    # --- 4. free-edge protrusions (filopodia-like): thin ridges in the wound region within 6 um (22 px) outside the cell
    #        outline that touch the outline (the Cellpose mask itself smooths filopodia away)
    ridge_thin = filters.sato(As, sigmas=[1.0, 1.5], black_ridges=False)
    outside = bg & morphology.dilation(cell > 0, morphology.disk(22)) & ~morphology.dilation(cell > 0, morphology.disk(2))
    nz = ridge_thin[bg & ~morphology.dilation(fg, morphology.disk(10))]
    thr_thin = float(nz.mean() + 6 * nz.std()) if nz.size > 1000 else np.inf
    prot = (ridge_thin > thr_thin) & outside
    prot = morphology.remove_small_objects(prot, 8)
    prot_sk = morphology.skeletonize(prot)
    prot_lab = measure.label(prot_sk, connectivity=2)
    # keep components that reach the cell outline (within 3 px) and are >= 1 um long
    rim = morphology.dilation(cell > 0, morphology.disk(3)) & ~(cell > 0)
    touching = np.unique(prot_lab[rim & prot_sk]); cnt = np.bincount(prot_lab.ravel())
    keep = np.zeros(prot_lab.max() + 1, bool); keep[touching] = True; keep &= cnt >= 4; keep[0] = False
    prot_edge = keep[prot_lab]
    # assign each protrusion to the nearest cell label
    _, idx = ndi.distance_transform_edt(cell == 0, return_indices=True)
    prot_owner = np.where(prot_edge, cell[idx[0], idx[1]], 0)
    prot_lab = measure.label(prot_edge, connectivity=2)
    free_edge_px = morphology.dilation(bg, morphology.disk(2)) & (cell > 0)

    rows = []
    for p in measure.regionprops(cell):
        m = cell == p.label
        if not (nuc == p.label).any(): continue
        inner = m & cyto
        sk = skel & m; area_um2 = p.area * PX ** 2
        w = ridge[sk]                                        # weight fibre pixels by ridge strength
        th = fib_theta[sk]
        if sk.sum() >= 20:
            c2 = np.sum(w * np.cos(2 * th)) / w.sum(); s2 = np.sum(w * np.sin(2 * th)) / w.sum()
            order = np.hypot(c2, s2)                          # 1 = all fibres parallel, 0 = isotropic
            mean_theta = 0.5 * np.degrees(np.arctan2(s2, c2)) # -90..90, 0 = along the migration axis
            align_mig = c2                                     # +1 parallel to migration axis, -1 perpendicular
        else:
            order = mean_theta = align_mig = np.nan
        seg = measure.label(sk, connectivity=2)
        seg_len = np.bincount(seg.ravel())[1:] * PX if seg.max() else np.array([])
        border = np.zeros(m.shape, bool); border[:2] = border[-2:] = True; border[:, :2] = border[:, -2:] = True
        rows.append(dict(
            image=name, condition=cond, side=side, label=p.label,
            touches_border=bool((m & (border | ~valid)).any()), leading_edge=bool(free_edge_px[m].any()),
            area_um2=area_um2,
            fibre_area_frac=float(fib[inner].mean()) if inner.any() else np.nan,   # fraction of cytoplasm covered by ridge pixels
            fibre_length_per_area=float(sk.sum() * PX / area_um2),                 # skeleton length (um) per um^2
            fibre_n_segments=int(len(seg_len)), fibre_seg_len_med_um=float(np.median(seg_len)) if len(seg_len) else np.nan,
            fibre_seg_len_p90_um=float(np.percentile(seg_len, 90)) if len(seg_len) else np.nan,
            fibre_order=order, fibre_mean_theta_deg=mean_theta, fibre_align_migration=align_mig,
            coherency_mean=float(coh[inner].mean()) if inner.any() else np.nan,
            ridge_mean=float(ridge[inner].mean()) if inner.any() else np.nan,
            puncta_per_100um2=float(punct[inner].sum() / area_um2 * 100),
            free_edge_len_um=float(free_edge_px[m].sum() * PX),
            protrusions_per_100um=float(len(np.unique(prot_lab[prot_owner == p.label])) / (free_edge_px[m].sum() * PX) * 100) if free_edge_px[m].sum() > 20 else np.nan,
            protrusion_len_med_um=float(np.median(np.bincount(prot_lab[prot_owner == p.label])[1:][np.bincount(prot_lab[prot_owner == p.label])[1:] > 0]) * PX) if (prot_owner == p.label).any() else np.nan,
        ))
    df = pd.DataFrame(rows)
    np.savez_compressed(os.path.join(outdir, f'{name}_fibres.npz'), skel=skel, fib=fib, ridge=ridge.astype(np.float32),
                        theta=fib_theta.astype(np.float32), coh=coh.astype(np.float32), punct=punct, prot=prot_edge)
    print(f'{name}: cells={len(df)} ridge thr(MAD)={thr:.4f} thr(SD)={thr_sd:.4f} fibre-covered cytoplasm median={df.fibre_area_frac.median():.3f} order median={df.fibre_order.median():.2f} puncta/100um2 median={df.puncta_per_100um2.median():.2f}', flush=True)
    return df

if __name__ == '__main__':
    src = sys.argv[1]; mask_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(src, 'cellpose_masks')
    if not os.path.isabs(mask_dir) and not os.path.isdir(mask_dir): mask_dir = os.path.join(src, mask_dir)
    outdir = os.path.join(src, 'fibre_analysis'); os.makedirs(outdir, exist_ok=True)
    dfs = [analyse(p, mask_dir, outdir) for p in sorted(glob.glob(os.path.join(glob.escape(src), '*_raw*.tif')))]
    df = pd.concat(dfs, ignore_index=True); df.to_csv(os.path.join(outdir, 'fibre_measurements.csv'), index=False)
    print('saved', len(df), '->', outdir)
