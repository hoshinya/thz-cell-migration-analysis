"""
Wound-healing polarity analysis for HeLa cells (Hoechst = R, phalloidin/F-actin = G, merged 8-bit RGB TIF).

Pipeline
  1. nuclei      : Hoechst channel -> Gaussian -> Otsu -> distance-transform watershed (splits touching nuclei)
  2. cell sheet  : F-actin channel -> Gaussian -> Otsu (x0.6) -> mask of the monolayer (holes > 2000 px kept open)
  3. cells       : marker-controlled watershed seeded by nuclei on a landscape =
                   CLAHE(F-actin) + 3 * Sato ridge filter (cortical actin) + 0.004 * distance-from-nucleus,
                   compact watershed (compactness 0.01) to suppress flooding along the bright free-edge actin band
  4. binucleate  : cells whose nucleus touches another nucleus (gap <= 2 px) are flagged (nucleus_touches_neighbour) for manual review
  5. features    : per-cell shape, orientation vs. migration axis, nucleus->cell-centroid offset (front-rear polarity),
                   distance to the wound edge, leading-edge flag; intensities on background-subtracted raw counts
                   (background = median of the wound region): mean/total F-actin, front/rear F-actin ratio,
                   integrated nuclear Hoechst and its ratio to the image's G1 peak (dna_content_rel)
Input: 16-bit 2-channel ImageJ stacks *16bit*.tif (ch0 = Hoechst, ch1 = phalloidin); falls back to the 8-bit RGB merges.
Usage: python wh_polarity.py <dir> [--masks cellpose_masks]   (Up = gap below the cells, Down = gap above the cells)
       with --masks, <name>_cp_cells.tif / <name>_cp_nuclei.tif from wh_cellpose.py replace steps 1-3.
"""
import numpy as np, tifffile, os, sys, glob, warnings
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters, morphology, measure, segmentation, feature, exposure
from PIL import Image
warnings.filterwarnings('ignore')

PX = 0.275  # um / pixel

def segment_nuclei(R, valid):
    Rs = filters.gaussian(R, 2, preserve_range=True)
    thr = filters.threshold_otsu(Rs[valid])
    bw = (Rs > 0.8 * thr) & valid
    bw = morphology.remove_small_objects(bw, 150); bw = ndi.binary_fill_holes(bw)
    bw = morphology.binary_opening(bw, morphology.disk(3))
    dist = ndi.distance_transform_edt(bw); dist_s = filters.gaussian(dist, 3)
    peaks = feature.peak_local_max(dist_s, min_distance=22, threshold_abs=6, labels=measure.label(bw), exclude_border=False)
    mk = np.zeros(bw.shape, np.int32); mk[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    lab = segmentation.watershed(-dist_s, mk, mask=bw)
    lab = morphology.remove_small_objects(lab, 300)
    return segmentation.relabel_sequential(lab)[0]

def sheet_mask(G, valid, sigma=3, k=0.6):
    Gb = filters.gaussian(G, sigma, preserve_range=True)
    thr = filters.threshold_otsu(Gb[valid])
    fg = (Gb > k * thr) & valid
    fg = morphology.remove_small_objects(fg, 3000)
    fg = morphology.remove_small_holes(fg, 2000)
    fg = morphology.binary_opening(fg, morphology.disk(2))
    return fg

def segment_cells(G, nuc, fg):
    Gn = exposure.equalize_adapthist(G / 255.0, kernel_size=128, clip_limit=0.01)
    Gs = filters.gaussian(Gn, 1.0)
    ridge = filters.sato(Gs, sigmas=[1.5, 2.5], black_ridges=False); ridge /= ridge.max() + 1e-9
    dn = ndi.distance_transform_edt(nuc == 0)
    land = filters.gaussian(Gs + 3 * ridge + 0.004 * dn, 1)
    # compactness > 0 (compact watershed) stops one basin from flooding along the bright, uniform
    # cortical-actin band at the free edge; boundaries stay image-driven where junctional actin is visible
    cell = segmentation.watershed(land, nuc, mask=fg, compactness=0.01)
    return cell, ridge

def flag_touching_nuclei(nuc):
    """Nuclei whose masks touch (gap <= 2 px). In HeLa these are often two nuclei of one binucleate cell, but they can
    also be two closely packed cells; automatic merging was not reliable (the actin ridge between them is not
    informative), so such cells are only flagged for manual review."""
    dil = morphology.dilation(nuc, morphology.disk(2))
    touching = {}
    for a in np.unique(nuc)[1:]:
        others = np.unique(nuc[(dil == a) & (nuc != a) & (nuc > 0)])
        for b in others:
            touching.setdefault(int(a), set()).add(int(b)); touching.setdefault(int(b), set()).add(int(a))
    return touching

def canonical_name(fname):
    """THz_Down_16bit -> withTHz_Down, woTHz_Up_16bit -> woTHz_Up, THzOFF_Up_raw16bit -> woTHz_Up,
    Cont_Up_raw16bit -> woTHz_Up (1022 control), Jasp_UP_raw16bit -> Jasp_Up (1022 jasplakinolide 10 nM, no THz), *_60x likewise"""
    n = fname.replace('_raw16bit', '').replace('_16bitUp', '').replace('_16bit', '').replace('_raw', '').replace('_60x', '')
    if n.startswith('Jasp'): cond = 'Jasp'
    elif n.startswith('woTHz') or n.startswith('Cont') or 'OFF' in n.upper(): cond = 'woTHz'
    else: cond = 'withTHz'
    side = 'Up' if '_up' in n.lower() or n.lower().endswith('up') else 'Down'
    return f'{cond}_{side}', cond, side

def load_image(path):
    """Returns nuclei (R) and actin (G) as float32 scaled to 0..255 (1st..99.9th percentile), a uint8 RGB for display,
    and the validity mask (stitching gaps = exactly zero in both channels)."""
    a = tifffile.imread(path)
    if a.ndim == 3 and a.shape[0] == 2:            # 16-bit ImageJ stack, CYX
        raw_n, raw_a = a[0].astype(np.float32), a[1].astype(np.float32)
        valid = ~((a[0] == 0) & (a[1] == 0))
    else:                                           # 8-bit RGB merge
        raw_n, raw_a = a[..., 0].astype(np.float32), a[..., 1].astype(np.float32)
        valid = ~((a[..., 0] == 0) & (a[..., 1] == 0))
    def scale(x):
        lo, hi = np.percentile(x[valid], [1, 99.9])
        return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1) * 255.0
    R, G = scale(raw_n), scale(raw_a)
    rgb = np.stack([R, G, np.zeros_like(R)], axis=-1).astype(np.uint8)
    return R, G, rgb, valid, (raw_n, raw_a)

def load_external_masks(mask_dir, fname):
    """<fname>_cp_cells.tif / _cp_nuclei.tif; if absent, any mask file whose canonical name (condition_side) matches."""
    cands = [fname] + [os.path.basename(p)[:-len('_cp_cells.tif')] for p in glob.glob(os.path.join(glob.escape(mask_dir), '*_cp_cells.tif'))
                       if canonical_name(os.path.basename(p)[:-len('_cp_cells.tif')])[0] == canonical_name(fname)[0]]
    for c in cands:
        fc = os.path.join(mask_dir, f'{c}_cp_cells.tif'); fn = os.path.join(mask_dir, f'{c}_cp_nuclei.tif')
        if os.path.exists(fc) and os.path.exists(fn):
            return tifffile.imread(fn).astype(np.int32), tifffile.imread(fc).astype(np.int32)
    return None, None

def match_nuclei_to_cells(nuc_ext, cell_ext):
    """Relabel so that nucleus label == cell label. Each cell keeps the nucleus with the largest overlap;
    cells without a nucleus and nuclei outside any cell are dropped (nuclei of one cell are merged)."""
    cell = cell_ext.copy(); nuc = np.zeros_like(nuc_ext)
    n_multi = 0
    for p in measure.regionprops(cell_ext):
        rr, cc = p.coords[:, 0], p.coords[:, 1]
        inside = nuc_ext[rr, cc]; inside = inside[inside > 0]
        if inside.size == 0:
            cell[cell == p.label] = 0; continue
        labs, counts = np.unique(inside, return_counts=True)
        keep = labs[counts > 0.5 * np.array([(nuc_ext == l).sum() for l in labs])]   # nuclei mostly inside this cell
        if keep.size == 0:
            keep = labs[[counts.argmax()]]
        if keep.size > 1: n_multi += 1
        m = np.isin(nuc_ext, keep) & (cell_ext == p.label)
        nuc[m] = p.label
    return nuc, cell, n_multi

def analyse(path, outdir, mask_dir=None):
    fname = os.path.basename(path)[:-4]
    name, cond, side = canonical_name(fname)
    # migration direction in image coordinates (row axis): Up -> cells move down (+row), Down -> cells move up (-row)
    mdir = +1 if side == 'Up' else -1

    R, G, a, valid, (raw_n, raw_a) = load_image(path)
    valid = morphology.binary_erosion(valid, morphology.disk(5))
    fg = sheet_mask(G, valid)
    method = 'watershed'
    nuc_ext, cell_ext = load_external_masks(mask_dir, fname) if mask_dir else (None, None)
    n_multi = 0
    if nuc_ext is not None:
        nuc, cell, n_multi = match_nuclei_to_cells(nuc_ext, cell_ext)
        cell[~valid] = 0; nuc[~valid] = 0
        fg = fg | (cell > 0)
        method = 'cellpose'
    else:
        nuc = segment_nuclei(R, valid)
        cell, ridge = segment_cells(G, nuc, fg)
    touching = flag_touching_nuclei(nuc)
    nuc_of_cell = nuc

    H, W = cell.shape
    border = np.zeros(cell.shape, bool); border[:2, :] = border[-2:, :] = border[:, :2] = border[:, -2:] = True
    touch_border = set(np.unique(cell[border | ~valid])) - {0}
    # free edge = sheet boundary facing background (not image border / invalid tiles)
    # wound = the largest cell-free region (holes inside the sheet are not the wound)
    bg_all = measure.label((~fg) & valid)
    if bg_all.max() > 0:
        sizes = np.bincount(bg_all.ravel()); sizes[0] = 0
        bg = bg_all == sizes.argmax()
    else:
        bg = np.zeros_like(fg)
    bg_dil = morphology.dilation(bg, morphology.disk(2))
    free_edge_px = bg_dil & (cell > 0)
    # distance of every pixel to the wound (background) region, and the nearest background pixel
    # (-> local wound direction, which differs from the global vertical axis where the sheet edge is oblique)
    dist_to_bg, nearest_bg = ndi.distance_transform_edt(~bg, return_indices=True)

    # --- intensity images: raw counts minus background (median of the cell-free wound region, per channel)
    bg_n = float(np.median(raw_n[bg])) if bg.any() else float(np.median(raw_n[valid]))
    bg_a = float(np.median(raw_a[bg])) if bg.any() else float(np.median(raw_a[valid]))
    # gain-free tile mosaics (wh_restitch.py) come with a tile-id map: subtract the wound background per source tile
    # (camera offset / illumination can differ slightly between tiles) and flag cells that straddle a tile seam
    tid_path = path[:-4] + '_tileid.tif'
    tid = tifffile.imread(tid_path) if os.path.exists(tid_path) else None
    tile_bg_rows = []
    if tid is not None:
        bgmap_n = np.full(raw_n.shape, bg_n, np.float32); bgmap_a = np.full(raw_a.shape, bg_a, np.float32)
        for c, (raw, tmap, bgmap, gbg) in enumerate([(raw_n, tid[0], bgmap_n, bg_n), (raw_a, tid[1], bgmap_a, bg_a)]):
            for t in np.unique(tmap[tmap > 0]):
                sel = bg & (tmap == t)
                v = float(np.median(raw[sel])) if sel.sum() >= 2000 else gbg
                bgmap[tmap == t] = v
                tile_bg_rows.append(dict(image=name, channel=['hoechst', 'actin'][c], tile=int(t), n_wound_px=int(sel.sum()), background=v,
                                         tile_area_px=int((tmap == t).sum())))
        In = raw_n - bgmap_n; Ia = raw_a - bgmap_a
        pd.DataFrame(tile_bg_rows).to_csv(os.path.join(outdir, f'{name}_tile_backgrounds.csv'), index=False)
    else:
        In = raw_n - bg_n; Ia = raw_a - bg_a

    rows = []
    props = {p.label: p for p in measure.regionprops(cell, intensity_image=G)}
    nprops = {p.label: p for p in measure.regionprops(nuc_of_cell, intensity_image=R)}
    for lab, p in props.items():
        if lab not in nprops: continue
        n = nprops[lab]
        cy, cx = p.centroid; ny, nx = n.centroid
        area = p.area * PX**2
        perim = p.perimeter * PX
        # orientation: skimage angle between row axis and major axis, in (-pi/2, pi/2]. Migration axis = row axis.
        theta = abs(np.degrees(p.orientation))           # 0 = parallel to migration axis, 90 = perpendicular
        ntheta = abs(np.degrees(n.orientation))
        # nucleus -> cell centroid offset, projected on migration direction (positive = cell body ahead of nucleus)
        dy, dx = (cy - ny) * PX, (cx - nx) * PX
        d_along = mdir * dy
        d_perp = -mdir * dx          # lateral component; positive = the cell's right-hand side when facing the wound
        d_norm = np.hypot(dy, dx)
        L = np.sqrt(p.area) * PX
        pol_angle = np.degrees(np.arctan2(d_perp, d_along))   # signed angle from the migration axis to the offset vector: 0 = toward wound, +-180 = away
        # local wound direction: nucleus centroid -> nearest background (wound) pixel
        iy, ix = int(round(ny)), int(round(nx))
        wy, wx = nearest_bg[0][iy, ix] - ny, nearest_bg[1][iy, ix] - nx
        wnorm = np.hypot(wy, wx)
        if wnorm > 0 and d_norm > 0:
            cosang = ((cy - ny) * wy + (cx - nx) * wx) / (np.hypot(cy - ny, cx - nx) * wnorm)
            sinang = ((cy - ny) * wx - (cx - nx) * wy) / (np.hypot(cy - ny, cx - nx) * wnorm)   # same sign convention as pol_angle
            pol_angle_local = np.degrees(np.arctan2(sinang, cosang))
            offset_along_local = d_norm * cosang
        else:
            pol_angle_local, offset_along_local = np.nan, np.nan
        wound_dir_deg = np.degrees(np.arctan2(wx, wy * mdir))  # local wound normal relative to the global migration axis
        # front / rear F-actin (background-subtracted raw counts): split the cell mask by the row through the nucleus centroid
        rr, cc = p.coords[:, 0], p.coords[:, 1]
        front = (rr - ny) * mdir > 0
        gi = Ia[rr, cc]
        f_int = gi[front].mean() if front.any() else np.nan
        r_int = gi[~front].mean() if (~front).any() else np.nan
        cell_mask = cell == lab
        nuc_mask = nuc_of_cell == lab
        nuc_int = In[nuc_mask]
        rows.append(dict(
            image=name, source_file=fname, method=method, condition=cond, side=side, label=lab,
            touches_border=lab in touch_border,
            leading_edge=bool(free_edge_px[cell_mask].any()),
            free_edge_len_um=float(free_edge_px[cell_mask].sum() * PX),
            dist_to_wound_um=float(dist_to_bg[int(round(ny)), int(round(nx))] * PX),
            nucleus_touches_neighbour=lab in touching,
            n_nuclei=int(len(np.unique(measure.label(nuc == lab))) - 1),
            area_um2=area, perimeter_um=perim,
            circularity=4 * np.pi * p.area / (p.perimeter**2 + 1e-9),
            solidity=p.solidity, eccentricity=p.eccentricity,
            major_um=p.major_axis_length * PX, minor_um=p.minor_axis_length * PX,
            aspect_ratio=p.major_axis_length / (p.minor_axis_length + 1e-9),
            theta_deg=theta,                     # cell long-axis angle to migration axis
            align_cos2=np.cos(2 * np.radians(theta)),  # +1 parallel, -1 perpendicular
            nuc_area_um2=n.area * PX**2, nuc_eccentricity=n.eccentricity, nuc_theta_deg=ntheta,
            nuc_cell_area_ratio=n.area / p.area,
            offset_along_um=d_along, offset_perp_um=d_perp, offset_norm=d_norm / L,
            offset_along_norm=d_along / L, polarity_angle_deg=pol_angle,
            polarity_angle_local_deg=pol_angle_local, offset_along_local_norm=offset_along_local / L,
            local_wound_dir_deg=wound_dir_deg,
            actin_front=f_int, actin_rear=r_int,
            actin_front_rear_ratio=f_int / (r_int + 1e-9),
            actin_mean=float(Ia[cell_mask].mean()), actin_total=float(Ia[cell_mask].sum()),
            nuc_hoechst_mean=float(nuc_int.mean()), nuc_hoechst_integrated=float(nuc_int.sum()),
            background_hoechst=bg_n, background_actin=bg_a,
            cy_px=cy, cx_px=cx, ny_px=ny, nx_px=nx,
            tile_main=int(np.bincount(tid[1][cell_mask]).argmax()) if tid is not None else -1,
            n_tiles=int(len(np.unique(tid[1][cell_mask]))) if tid is not None else 1,
        ))
    df = pd.DataFrame(rows)
    # DNA content proxy: integrated nuclear Hoechst / G1 peak (mode of the lower half of the distribution, mononucleate cells)
    v = df.loc[df.n_nuclei == 1, 'nuc_hoechst_integrated'].values
    if len(v) >= 10:
        from scipy.stats import gaussian_kde
        lo, hi = np.percentile(v, [2, 98]); vv = v[(v > lo) & (v < hi)]
        xs = np.linspace(lo, np.percentile(vv, 70), 400)       # G1 peak = mode within the lower part of the distribution
        g1 = float(xs[gaussian_kde(vv, bw_method=0.25)(xs).argmax()])
    else:
        g1 = float(np.median(v)) if len(v) else np.nan
    df['dna_content_rel'] = df.nuc_hoechst_integrated / g1
    df['g1_reference'] = g1

    # QC overlay: yellow = cell, cyan = nucleus, magenta = excluded (border / invalid), white = leading-edge cells
    ov = a.copy()
    cb = segmentation.find_boundaries(cell, mode='outer')
    ov[cb] = [255, 255, 0]
    for lab in df.loc[df.leading_edge, 'label']:
        ov[segmentation.find_boundaries(cell == lab, mode='outer')] = [255, 255, 255]
    for lab in touch_border:
        ov[segmentation.find_boundaries(cell == lab, mode='outer')] = [255, 0, 255]
    ov[segmentation.find_boundaries(nuc, mode='outer')] = [0, 255, 255]
    # arrows are drawn later with matplotlib; save raw overlay
    Image.fromarray(ov).save(os.path.join(outdir, f'{name}_segmentation.png'))
    np.savez_compressed(os.path.join(outdir, f'{name}_labels.npz'), nuc=nuc, cell=cell, fg=fg)
    print(f'{name} [{method}]: nuclei={len(np.unique(nuc)) - 1} cells={len(df)} multinucleate={n_multi} touching_nucleus_pairs={sum(len(v) for v in touching.values()) // 2} '
          f'border_excluded={int(df.touches_border.sum())} leading_edge={int(df.leading_edge.sum())}', flush=True)
    return df

if __name__ == '__main__':
    args = [x for x in sys.argv[1:] if not x.startswith('--')]
    src = args[0] if args else '.'
    mask_dir = None
    if '--masks' in sys.argv:
        mask_dir = sys.argv[sys.argv.index('--masks') + 1]
        if not os.path.isabs(mask_dir): mask_dir = os.path.join(src, mask_dir)
    outdir = os.path.join(src, 'polarity_analysis' + ('_cellpose' if mask_dir else '')); os.makedirs(outdir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(glob.escape(src), '*16bit*.tif'))) or sorted(glob.glob(os.path.join(glob.escape(src), '*.tif')))
    files = [f for f in files if not f.endswith('_tileid.tif')]
    dfs = [analyse(p, outdir, mask_dir) for p in files]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(os.path.join(outdir, 'cell_measurements.csv'), index=False)
    print('saved', len(df), 'cells ->', outdir)
