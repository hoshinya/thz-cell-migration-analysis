"""
Cellpose-SAM segmentation of the 16-bit 2-channel wound-healing images (ch0 = Hoechst, ch1 = phalloidin).

Run on a PC (GPU recommended, CPU works but is slow):
    pip install cellpose            # >= 4.0 ; first run downloads the cpsam model (~1.2 GB) from Hugging Face
    python wh_cellpose.py "D:\\...\\20260910 WH 固定"
Outputs, next to the images, in cellpose_masks/:
    <name>_cp_cells.tif    uint32 label image of whole cells (0 = background)
    <name>_cp_nuclei.tif   uint32 label image of nuclei
    <name>_cp_overlay.png  QC overlay (yellow = cells, cyan = nuclei)
These masks are read by wh_polarity.py (--masks cellpose_masks) instead of the watershed segmentation.
"""
import os, sys, glob, time, numpy as np, tifffile
from PIL import Image

CELL_DIAM_PX = 160     # HeLa in the monolayer: ~45 um = 160 px at 0.275 um/px (cpsam rescales to 30 px)
NUC_DIAM_PX = 60       # nuclei ~17 um

def norm(ch):
    lo, hi = np.percentile(ch, [1, 99.5])
    return np.clip((ch.astype(np.float32) - lo) / (hi - lo + 1e-6), 0, 1)

def load_pair(ho_path, ph_path):
    """Stitched HO and PH canvases (stitched separately, tile positions agree within 1-2 px): crop to the common size,
    zero where both channels are zero (canvas padding). Identical logic to the container-side stack builder."""
    ho = tifffile.imread(ho_path); ph = tifffile.imread(ph_path)
    H = min(ho.shape[0], ph.shape[0]); W = min(ho.shape[1], ph.shape[1])
    ho = ho[:H, :W]; ph = ph[:H, :W]
    st = np.stack([ho, ph], 0).astype(np.uint16); st[:, (ho == 0) & (ph == 0)] = 0
    return st

def find_inputs(src):
    """(name, path or (HO, PH) pair). 1) *16bit*.tif 2-channel stacks in src; 2) stitched HO/PH pairs under src/生データ.
    Layouts: <cond>/<side>_Hochest33342/stitched/HO_stitched.tif + <cond>/<side>_Phalloidin/stitched/PH_stitched.tif  (0914, 0919 ON)
             <cond>/<side>/HO/stitched/HO_stitched.tif + <cond>/<side>/PH/stitched/PH_stitched.tif                  (0919 OFF)
             <cond>/<side>/20XHochest33342/stitched/HO_stitched.tif + <cond>/<side>/20XPhalloidin/stitched/PH_stitched.tif (0924)
    <cond> = any sub-folder of 生データ (spaces removed in the output name, e.g. 'THz ON' -> THzON)."""
    items = [(os.path.basename(f)[:-4], f) for f in sorted(glob.glob(os.path.join(glob.escape(src), '*16bit*.tif')))]
    raw = os.path.join(src, '生データ')   # 生データ; 1022 layout has the condition folders directly under the experiment folder
    if not os.path.isdir(raw): raw = src
    for cond in sorted(os.listdir(raw)):
        cdir = os.path.join(raw, cond)
        if not os.path.isdir(cdir): continue
        for side in ['Up', 'UP', 'Down']:
            sname = 'Up' if side.upper() == 'UP' else 'Down'
            for ho_rel, ph_rel in [(f'{side}_Hochest33342/stitched/HO_stitched.tif', f'{side}_Phalloidin/stitched/PH_stitched.tif'),
                                   (f'{side}/HO/stitched/HO_stitched.tif', f'{side}/PH/stitched/PH_stitched.tif'),
                                   (f'{side}/20XHochest33342/stitched/HO_stitched.tif', f'{side}/20XPhalloidin/stitched/PH_stitched.tif')]:   # 0924
                ho = os.path.join(cdir, *ho_rel.split('/')); ph = os.path.join(cdir, *ph_rel.split('/'))
                if os.path.exists(ho) and os.path.exists(ph):
                    items.append((f'{cond.replace(" ", "")}_{sname}_raw16bit', (ho, ph)))
                    break
    return items

def main(src):
    from cellpose import models, core
    from skimage import segmentation
    gpu = core.use_gpu()
    print('GPU:', gpu)
    model = models.CellposeModel(gpu=gpu)          # default pretrained model = cpsam_v2
    out = os.path.join(src, 'cellpose_masks'); os.makedirs(out, exist_ok=True)
    for name, f in find_inputs(src):
        if os.path.exists(os.path.join(out, f'{name}_cp_cells.tif')):
            print(f'{name}: masks exist, skipped', flush=True); continue
        a = tifffile.imread(f) if isinstance(f, str) else load_pair(*f)      # (2, H, W) uint16
        nuc, act = norm(a[0]), norm(a[1])
        t0 = time.time()
        # whole cells: actin + nuclei (+ empty third channel); nuclei: nuclear channel only
        img_cells = np.stack([act, nuc, np.zeros_like(act)], axis=-1)
        cells, _, _ = model.eval(img_cells, channel_axis=-1, diameter=CELL_DIAM_PX, flow_threshold=0.4,
                                 cellprob_threshold=0.0, min_size=800, batch_size=8 if gpu else 2)
        img_nuc = np.stack([nuc, np.zeros_like(nuc), np.zeros_like(nuc)], axis=-1)
        nuclei, _, _ = model.eval(img_nuc, channel_axis=-1, diameter=NUC_DIAM_PX, flow_threshold=0.4,
                                  cellprob_threshold=0.0, min_size=300, batch_size=8 if gpu else 2)
        tifffile.imwrite(os.path.join(out, f'{name}_cp_cells.tif'), cells.astype(np.uint32), compression='zlib')
        tifffile.imwrite(os.path.join(out, f'{name}_cp_nuclei.tif'), nuclei.astype(np.uint32), compression='zlib')
        rgb = np.stack([(nuc * 255).astype(np.uint8), (act * 255).astype(np.uint8), np.zeros(nuc.shape, np.uint8)], axis=-1)
        rgb[segmentation.find_boundaries(cells, mode='outer')] = [255, 255, 0]
        rgb[segmentation.find_boundaries(nuclei, mode='outer')] = [0, 255, 255]
        Image.fromarray(rgb).save(os.path.join(out, f'{name}_cp_overlay.png'))
        print(f'{name}: cells={cells.max()} nuclei={nuclei.max()}  ({time.time() - t0:.0f} s)', flush=True)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
