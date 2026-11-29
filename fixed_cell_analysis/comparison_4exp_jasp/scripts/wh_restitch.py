"""
Gain-free re-stitch of the raw microscope tiles.
The user's stitcher writes  stitched = gain_i * (tile_i - background) + background  (per-tile gain matching, gains 0.8-1.2)
and blends the overlaps. For intensity measurements we rebuild the mosaic from the untouched tiles:
  * tile positions from *_stitch_info.json (positions_px) when available, otherwise by normalised cross-correlation
    (cv2.matchTemplate) of each raw tile against the user's stitched canvas
  * every canvas pixel takes the value of ONE tile (the tile whose centre is nearest, i.e. Voronoi assignment), no gain, no blending
  * the mosaic is then cropped to exactly the geometry of the previously analysed stack, so the existing Cellpose masks apply
  * a tile-id map (which tile each pixel came from) is saved next to the stack for per-tile background and seam flags
  * the only pixel operation is the replacement of camera hot pixels (fixed-pattern spikes > 200 counts above the brightest
    neighbour, ~0.1 % of pixels) by the 3x3 median - the user's stitcher does the same (remove_hot) - no scaling of counts
Usage: python wh_restitch.py <tiles root> <out dir>
"""
import os, sys, glob, json, numpy as np, tifffile, cv2
from scipy import ndimage as ndi
HOT_SPIKE = 200   # counts above the brightest 8-neighbour -> camera hot pixel (fixed pattern, ~0.1 % of pixels, +1.5 counts/px on average)
FP8 = np.ones((3, 3), bool); FP8[1, 1] = False

def fix_hot(t):
    """Replace isolated spikes (pixel > max of its 8 neighbours + HOT_SPIKE) by the 3x3 median. No other change to the counts."""
    tf = t.astype(np.float32)
    hot = (tf - ndi.maximum_filter(tf, footprint=FP8)) > HOT_SPIKE
    out = t.copy(); out[hot] = ndi.median_filter(t, 3)[hot]
    return out, int(hot.sum())

ROOT = os.path.dirname(os.path.abspath(__file__))
SC = os.path.dirname(ROOT)      # scratchpad

SETS = {
    # key: (tiles dir, stitched canvas (for registration/verification), crop, out name)
    '0910_withTHz_Up':   dict(canvas='wh/raw/withTHz_Up_{ch}.tif',   ref='wh/raw_stacks/withTHz_Up_raw.tif',   crop='0910', name='withTHz_Up_raw'),
    '0910_withTHz_Down': dict(canvas='wh/raw/withTHz_Down_{ch}.tif', ref='wh/raw_stacks/withTHz_Down_raw.tif', crop='0910', name='withTHz_Down_raw'),
    '0910_woTHz_Up':     dict(canvas='wh/raw/woTHz_Up_{ch}.tif',     ref='wh/raw_stacks/woTHz_Up_raw.tif',     crop='0910', name='woTHz_Up_raw'),
    '0910_woTHz_Down':   dict(canvas='wh/raw/woTHz_Down_{ch}.tif',   ref='wh/raw_stacks/woTHz_Down_raw.tif',   crop='0910', name='woTHz_Down_raw'),
    '0914_withTHz_Up':   dict(canvas='wh2/raw/THzON_Up_{ch}.tif',    ref='wh2/stacks/THzON_Up_raw16bit.tif',    crop='min',  name='THzON_Up_raw16bit'),
    '0914_withTHz_Down': dict(canvas='wh2/raw/THzON_Down_{ch}.tif',  ref='wh2/stacks/THzON_Down_raw16bit.tif',  crop='min',  name='THzON_Down_raw16bit'),
    '0914_woTHz_Up':     dict(canvas='wh2/raw/THzOFF_Up_{ch}.tif',   ref='wh2/stacks/THzOFF_Up_raw16bit.tif',   crop='min',  name='THzOFF_Up_raw16bit'),
    '0914_woTHz_Down':   dict(canvas='wh2/raw/THzOFF_Down_{ch}.tif', ref='wh2/stacks/THzOFF_Down_raw16bit.tif', crop='min',  name='THzOFF_Down_raw16bit'),
    '0919_withTHz_Up':   dict(canvas='wh3/raw/THzON_Up_{ch}.tif',    ref='wh3/stacks/THzON_Up_raw16bit.tif',    crop='min',  name='THzON_Up_raw16bit'),
    '0919_withTHz_Down': dict(canvas='wh3/raw/THzON_Down_{ch}.tif',  ref='wh3/stacks/THzON_Down_raw16bit.tif',  crop='min',  name='THzON_Down_raw16bit'),
    '0919_woTHz_Up':     dict(canvas='wh3/raw/THzOFF_Up_{ch}.tif',   ref='wh3/stacks/THzOFF_Up_raw16bit.tif',   crop='min',  name='THzOFF_Up_raw16bit'),
    '0919_woTHz_Down':   dict(canvas='wh3/raw/THzOFF_Down_{ch}.tif', ref='wh3/stacks/THzOFF_Down_raw16bit.tif', crop='min',  name='THzOFF_Down_raw16bit'),
    '0924_withTHz_Up':   dict(canvas='wh5/raw/THzON_Up_{ch}.tif',    ref='wh5/stacks/THzON_Up_raw16bit.tif',    crop='min',  name='THzON_Up_raw16bit'),
    '0924_withTHz_Down': dict(canvas='wh5/raw/THzON_Down_{ch}.tif',  ref='wh5/stacks/THzON_Down_raw16bit.tif',  crop='min',  name='THzON_Down_raw16bit'),
    '0924_woTHz_Up':     dict(canvas='wh5/raw/THzOFF_Up_{ch}.tif',   ref='wh5/stacks/THzOFF_Up_raw16bit.tif',   crop='min',  name='THzOFF_Up_raw16bit'),
    '0924_woTHz_Down':   dict(canvas='wh5/raw/THzOFF_Down_{ch}.tif', ref='wh5/stacks/THzOFF_Down_raw16bit.tif', crop='min',  name='THzOFF_Down_raw16bit'),
    '1022_Cont_Up': dict(canvas='wh6/raw/Cont_Up_{ch}.tif', ref='wh6/stacks/Cont_Up_raw16bit.tif', crop='min', name='Cont_Up_raw16bit'),
    '1022_Cont_Down': dict(canvas='wh6/raw/Cont_Down_{ch}.tif', ref='wh6/stacks/Cont_Down_raw16bit.tif', crop='min', name='Cont_Down_raw16bit'),
    '1022_THz_Up': dict(canvas='wh6/raw/THz_Up_{ch}.tif', ref='wh6/stacks/THz_Up_raw16bit.tif', crop='min', name='THz_Up_raw16bit'),
    '1022_THz_Down': dict(canvas='wh6/raw/THz_Down_{ch}.tif', ref='wh6/stacks/THz_Down_raw16bit.tif', crop='min', name='THz_Down_raw16bit'),
    '1022_Jasp_Up': dict(canvas='wh6/raw/Jasp_Up_{ch}.tif', ref='wh6/stacks/Jasp_Up_raw16bit.tif', crop='min', name='Jasp_Up_raw16bit'),
    '1022_Jasp_Down': dict(canvas='wh6/raw/Jasp_Down_{ch}.tif', ref='wh6/stacks/Jasp_Down_raw16bit.tif', crop='min', name='Jasp_Down_raw16bit'),
}
_c = os.path.join(SC, 'wh/raw/crop_offsets.json'); CROP0910 = json.load(open(_c)) if os.path.exists(_c) else {}

def tiles_of(d, ch):
    js = os.path.join(d, f'{ch}_stitch_info.json')
    if os.path.exists(js):
        info = json.load(open(js))
        files = [os.path.join(d, f'{ch}_{f}') for f in info['files']]
        return files, [tuple(p) for p in info['positions_px']], info
    files = sorted(glob.glob(os.path.join(glob.escape(d), f'{ch}_*.tif')))
    return files, None, None

def register(tile, canvas):
    """Position (y, x) of a raw tile inside the stitched canvas by normalised cross-correlation (gain invariant)."""
    t = np.log1p(tile.astype(np.float32)); c = np.log1p(canvas.astype(np.float32))
    res = cv2.matchTemplate(c, t, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return (loc[1], loc[0]), float(mx)

SHADING = None   # optional: dict from wh_shading.py -> flat-field correction of each tile (sensitivity analysis only)

def shading_factor(coef, h, w):
    u = (np.arange(w) - w / 2) / w; v = (np.arange(h) - h / 2) / h
    return np.exp(coef[0] * u + coef[1] * u**2)[None, :] * np.exp(coef[2] * v + coef[3] * v**2)[:, None]

def mosaic(files, pos, shape, bg=None, shading=None):
    """Voronoi mosaic: each pixel from the tile whose centre is nearest (among tiles covering it)."""
    H, W = shape
    yy, xx = np.mgrid[:H, :W]
    best = np.full((H, W), np.inf, np.float32); tid = np.zeros((H, W), np.uint8); out = np.zeros((H, W), np.uint16)
    tiles = []; n_hot = []
    for f in files:
        t, nh = fix_hot(tifffile.imread(f)); tiles.append(t); n_hot.append(nh)
    if shading is not None:      # t' = bg + (t - bg) / S(x, y): divides the signal by the illumination profile (1 at the tile centre)
        S = shading_factor(shading, *tiles[0].shape)
        tiles = [np.clip((b := (bg if bg is not None else np.percentile(t, 5))) + (t.astype(np.float32) - b) / S, 0, 65535).astype(np.uint16) for t in tiles]
    mosaic.n_hot = n_hot
    for i, (t, (y, x)) in enumerate(zip(tiles, pos)):
        h, w = t.shape
        y0, x0 = max(y, 0), max(x, 0); y1, x1 = min(y + h, H), min(x + w, W)
        if y1 <= y0 or x1 <= x0: continue
        d = np.hypot(yy[y0:y1, x0:x1] - (y + h / 2), xx[y0:y1, x0:x1] - (x + w / 2)).astype(np.float32)
        sel = d < best[y0:y1, x0:x1]
        best[y0:y1, x0:x1][sel] = d[sel]
        out[y0:y1, x0:x1][sel] = t[y0 - y:y1 - y, x0 - x:x1 - x][sel]
        tid[y0:y1, x0:x1][sel] = i + 1
    return out, tid

def verify(files, pos, tid, canvas):
    """Per tile: linear fit stitched = a * raw + b in the tile's own region (30 px away from seams) -> a = applied gain."""
    from scipy import ndimage as ndi
    rows = []
    for i, (f, (y, x)) in enumerate(zip(files, pos)):
        t = fix_hot(tifffile.imread(f))[0].astype(np.float64); h, w = t.shape
        reg = tid == i + 1
        reg = ndi.binary_erosion(reg, iterations=30)
        ys, xs = np.where(reg)
        a = t[ys - y, xs - x]; b = canvas[ys, xs].astype(np.float64)
        ok = (a > 0) & (b > 0)
        A = np.vstack([a[ok], np.ones(ok.sum())]).T
        coef, *_ = np.linalg.lstsq(A, b[ok], rcond=None)
        r = np.corrcoef(a[ok], b[ok])[0, 1]
        rows.append(dict(tile=os.path.basename(f), y=int(y), x=int(x), n_px=int(ok.sum()), gain_fit=round(float(coef[0]), 4), icpt=round(float(coef[1]), 1), r=round(float(r), 5),
                         tile_median=float(np.median(t)), tile_p99=float(np.percentile(t, 99))))
    return rows

def build(key, cfg, tiles_root, outdir):
    d = os.path.join(tiles_root, key)
    chans = {}; report = {'set': key, 'channels': {}}
    for ch in ['HO', 'PH']:
        files, pos, info = tiles_of(d, ch)
        canvas = tifffile.imread(os.path.join(SC, cfg['canvas'].format(ch=ch)))
        if pos is None:                                   # no JSON -> register each tile to the user's stitched canvas
            pos, nccs = [], []
            for f in files:
                p, s = register(tifffile.imread(f), canvas); pos.append(p); nccs.append(s)
            report['channels'][ch] = {'positions_source': 'ncc_to_stitched', 'ncc': [round(v, 4) for v in nccs]}
        else:
            report['channels'][ch] = {'positions_source': 'stitch_info.json', 'json_gains': [round(g, 4) for g in info['gains']], 'json_background': info['background']}
        exp = key.split('_')[0]
        shading = SHADING[f'{exp}_{ch}']['coef'] if SHADING else None
        m, tid = mosaic(files, pos, canvas.shape, bg=info['background'] if info else None, shading=shading)
        if shading is not None: report['channels'][ch]['shading_coef'] = shading
        report['channels'][ch].update(hot_pixels_replaced=mosaic.n_hot, positions=[[int(a), int(b)] for a, b in pos], files=[os.path.basename(f) for f in files],
                                      verify=verify(files, pos, tid, canvas), canvas_shape=list(canvas.shape))
        chans[ch] = (m, tid)
    ref = tifffile.imread(os.path.join(SC, cfg['ref']))
    _, Hs, Ws = ref.shape
    stack = []; tids = []
    for ch in ['HO', 'PH']:
        m, tid = chans[ch]
        if cfg['crop'] == '0910':
            dy, dx = CROP0910[f'{cfg["name"].replace("_raw", "")}_{ch}']
        else:
            dy, dx = 0, 0
        stack.append(m[dy:dy + Hs, dx:dx + Ws]); tids.append(tid[dy:dy + Hs, dx:dx + Ws])
        report['channels'][ch]['crop'] = [int(dy), int(dx), int(Hs), int(Ws)]
    stack = np.stack(stack); assert stack.shape == ref.shape, (stack.shape, ref.shape)
    # sanity: the gain-free stack must be nearly proportional to the previously analysed (gain-matched) stack, per channel
    for c, ch in enumerate(['HO', 'PH']):
        a = stack[c].astype(np.float64).ravel(); b = ref[c].astype(np.float64).ravel(); ok = (a > 0) & (b > 0)
        report['channels'][ch]['corr_with_previous_stack'] = round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 5)
    tifffile.imwrite(os.path.join(outdir, cfg['name'] + '.tif'), stack, photometric='minisblack')
    tifffile.imwrite(os.path.join(outdir, cfg['name'] + '_tileid.tif'), np.stack(tids), photometric='minisblack')
    json.dump(report, open(os.path.join(outdir, cfg['name'] + '_restitch.json'), 'w'), indent=1, ensure_ascii=False)
    for ch in ['HO', 'PH']:
        v = report['channels'][ch]
        print(f"{key} {ch}: pos={v['positions_source']} gains(fit)={[r['gain_fit'] for r in v['verify']]} r={[r['r'] for r in v['verify']]} corr_prev={v['corr_with_previous_stack']}"
              + (f" ncc={v['ncc']}" if 'ncc' in v else ''), flush=True)
    return report

if __name__ == '__main__':
    tiles_root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    only = [a for a in sys.argv[3:] if not a.startswith('--')]  # optional subset of keys
    if '--shading' in sys.argv: SHADING = json.load(open(sys.argv[sys.argv.index('--shading') + 1]))
    for key, cfg in SETS.items():
        if only and not any(o in key for o in only): continue
        build(key, cfg, tiles_root, outdir)
