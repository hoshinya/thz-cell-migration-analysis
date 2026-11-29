"""
Filopodia / microspike analysis on 60x phalloidin montages of the wound edge (no nuclear channel).
  1. sheet mask  : Gaussian(4 px) > Otsu on log intensity (valid pixels), holes < 5000 px filled; wound = largest cell-free region
  2. free edge   : sheet boundary touching the wound; split into 50 um bins along the edge (x coordinate)
  3. filopodia   : thin ridges (Sato, sigma 1.5-2.5 px ~ 0.15-0.25 um) in the band 0-15 um outside the sheet mask,
                   threshold = wound-noise median + 5 MAD and > 2x the local mean ridge of surrounding wound pixels (61 px, masked), skeletonised, kept if they touch the sheet outline
                   and are >= 1 um long; length = skeleton pixel count x pixel size
  4. per bin     : tips (skeleton end points away from the outline) / 100 um of edge, length per tip; per image summary
Usage: python wh_filopodia.py <dir with *_60x.tif> [pixel_size_um]
"""
import os, sys, glob, numpy as np, pandas as pd, tifffile, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wh_polarity import canonical_name
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
warnings.filterwarnings('ignore')

def count_tips(fsk, rim, prune=4):
    """Skeleton end points (1 neighbour) after removing spurs shorter than `prune` px, not at the sheet outline = filopodia tips;
    branched clusters count once per tip."""
    sk = fsk.copy(); K = np.ones((3, 3), np.uint8)
    for _ in range(prune):
        nb = ndi.convolve(sk.astype(np.uint8), K, mode='constant') - sk.astype(np.uint8)
        sk &= ~((nb == 1) & ~rim)
    nb = ndi.convolve(sk.astype(np.uint8), K, mode='constant') - sk.astype(np.uint8)
    return sk & (nb == 1) & ~rim

def analyse(path, PX, outdir):
    name = os.path.basename(path)[:-4]
    _, cond, side = canonical_name(name)
    A = tifffile.imread(path).astype(np.float32)
    valid = morphology.binary_erosion(A > 0, morphology.disk(6))
    As = filters.gaussian(A, 4, preserve_range=True)
    thr = np.exp(filters.threshold_otsu(np.log1p(As[valid])))
    sheet = (As > thr) & valid
    sheet = morphology.remove_small_objects(sheet, 20000)
    sheet = morphology.remove_small_holes(sheet, 5000)
    bg_all = measure.label((~sheet) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0
    wound = bg_all == sizes.argmax()
    bgval = float(np.median(A[wound]))
    B = np.clip(A - bgval, 0, None)
    edge = morphology.dilation(wound, morphology.disk(2)) & sheet
    # --- thin ridges outside the sheet
    band_px = int(round(15 / PX))
    dsheet = ndi.distance_transform_edt(~sheet)                      # distance outside the sheet (0 inside)
    band = wound & (dsheet <= band_px) & (dsheet > 2)
    Bs = filters.gaussian(B, 1.0, preserve_range=True)
    ridge = filters.sato(Bs, sigmas=[1.5, 2.5], black_ridges=False)
    far = wound & (dsheet > band_px + 60)
    # (a) global robust threshold from the far wound (median + 5 MAD); (b) local contrast: the ridge must exceed 2x the mean
    #     ridge response of the surrounding wound pixels (61-px masked window) - this rejects the noise meshes that appear in
    #     stitched tiles with higher gain, while the cell edge itself is excluded from the local mean
    noise_r = ridge[far] if far.sum() > 5000 else ridge[wound]
    thr_r = float(np.median(noise_r) + 5 * 1.4826 * np.median(np.abs(noise_r - np.median(noise_r))))
    Wm = wound.astype(np.float32)
    loc = ndi.uniform_filter(ridge * Wm, 61) / np.maximum(ndi.uniform_filter(Wm, 61), 1e-6)
    fil = (ridge > thr_r) & (ridge > 2.0 * loc) & band
    fil = morphology.remove_small_objects(fil, 10)
    sk = morphology.skeletonize(fil)
    lab = measure.label(sk, connectivity=2)
    rim = (dsheet <= 4) & ~sheet
    touching = np.unique(lab[rim & sk]); cnt = np.bincount(lab.ravel())
    min_len = int(round(1.0 / PX))
    keep = np.zeros(lab.max() + 1, bool); keep[touching] = True; keep &= cnt >= min_len; keep[0] = False
    fsk = keep[lab]; flab = measure.label(fsk, connectivity=2)
    props = measure.regionprops(flab)
    tips = count_tips(fsk, rim); tip_lab = flab[tips]; tips_per = np.bincount(tip_lab, minlength=flab.max() + 1)
    # --- bins along the edge (by x); edge length per bin from the boundary pixel count
    ey, ex = np.where(edge)
    bin_um = 50.0; bins = np.floor(ex * PX / bin_um).astype(int)
    edge_len = {b: float((bins == b).sum() * PX) for b in np.unique(bins)}
    # assign filopodia to the nearest edge pixel's bin
    _, idx = ndi.distance_transform_edt(~edge, return_indices=True)
    rows = []
    for p in props:
        y, x = p.coords[:, 0], p.coords[:, 1]
        ny, nx = idx[0][y[0], x[0]], idx[1][y[0], x[0]]
        nt = int(max(1, tips_per[p.label]))
        rows.append(dict(image=name, condition=cond, side=side, label=p.label, length_um=float(p.area * PX), n_tips=nt,
                         length_per_tip_um=float(p.area * PX / nt), long_cluster=bool(p.area * PX > 15),
                         bin=int(np.floor(nx * PX / bin_um)), x_px=float(x.mean()), y_px=float(y.mean()),
                         mean_ridge=float(ridge[y, x].mean()), mean_intensity=float(B[y, x].mean())))
    fdf = pd.DataFrame(rows)
    brows = []
    for b, L in edge_len.items():
        if L < 20: continue
        sub = fdf[fdf.bin == b] if len(fdf) else fdf
        n = int(len(sub)); nt = int(sub.n_tips.sum()) if n else 0
        brows.append(dict(image=name, condition=cond, side=side, bin=b, edge_len_um=L, n_components=n, n_tips=nt,
                          per_100um=nt / L * 100, components_per_100um=n / L * 100,
                          len_med_um=float(sub.length_per_tip_um.median()) if n else np.nan))
    bdf = pd.DataFrame(brows)
    np.savez_compressed(os.path.join(outdir, f'{name}_filo.npz'), sheet=sheet, edge=edge, fil=fsk, band=band, wound=wound)
    print(f'{name}: sheet thr={thr:.0f} bg={bgval:.0f} ridge thr={thr_r:.2f} edge={edge.sum()*PX:.0f} um  components={len(props)} tips={int(fdf.n_tips.sum()) if len(fdf) else 0}  '
          f'tips per 100 um={(fdf.n_tips.sum() if len(fdf) else 0)/(edge.sum()*PX)*100:.1f}  len/tip med={fdf.length_per_tip_um.median() if len(fdf) else np.nan:.2f} um', flush=True)
    return fdf, bdf

if __name__ == '__main__':
    src = sys.argv[1]; PX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.275 * 20 / 60
    outdir = os.path.join(src, 'filopodia_analysis'); os.makedirs(outdir, exist_ok=True)
    F, Bn = [], []
    for p in sorted(glob.glob(os.path.join(glob.escape(src), '*_60x.tif'))):
        f, b = analyse(p, PX, outdir); F.append(f); Bn.append(b)
    pd.concat(F, ignore_index=True).to_csv(os.path.join(outdir, 'filopodia.csv'), index=False)
    pd.concat(Bn, ignore_index=True).to_csv(os.path.join(outdir, 'filopodia_per_50um_bin.csv'), index=False)
    print('saved ->', outdir)
