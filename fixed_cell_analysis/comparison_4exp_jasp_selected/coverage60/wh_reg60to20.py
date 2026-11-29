"""Register each 60x mosaic to the corresponding 20x raw-tile phalloidin image (translation + small scale search),
then determine which selected cells (20x Cellpose masks) lie entirely inside the valid area of the 60x mosaic.
Outputs: <out>/registration.json, <out>/coverage_cells.csv, <out>/coverage_summary.csv, <out>/check_<set>.png
Usage: python wh7/wh_reg60to20.py <out> [set_filter]"""
import os, sys, json, numpy as np, pandas as pd, tifffile, cv2
from scipy import ndimage as ndi
from skimage import filters, measure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, 'wh7'); from wh_cortex_contrast20 import SETS, SEL
out = sys.argv[1]; os.makedirs(out, exist_ok=True); filt = sys.argv[2] if len(sys.argv) > 2 else ''
PX20, PX60 = 0.275, 0.275 * 20 / 60
SCALES = [round(2.98 + 0.01 * i, 2) for i in range(20)]   # 2.98 .. 3.17
M60 = {('20260914', 'THzON_Down'): 'x60_mosaics/0914/THzON_Down_60x.tif', ('20260914', 'THzON_Up'): 'x60_mosaics/0914/THzON_Up_60x.tif',
       ('20260914', 'THzOFF_Down'): 'x60_mosaics/0914/THzOFF_Down_60x.tif', ('20260914', 'THzOFF_Up'): 'x60_mosaics/0914/THzOFF_Up_60x.tif',
       ('20260919', 'THzON_Down'): 'x60_mosaics/0919/THzON_Down_60x.tif', ('20260919', 'THzON_Up'): 'x60_mosaics/0919/THzON_Up_60x.tif',
       ('20260919', 'THzOFF_Down'): 'x60_mosaics/0919/THzOFF_Down_60x.tif', ('20260919', 'THzOFF_Up'): 'x60_mosaics/0919/THzOFF_Up_60x.tif',
       ('20261022', 'THz_Down'): 'wh6/x60_raw/THz_Down_60x.tif', ('20261022', 'THz_Up'): 'wh6/x60_raw/THz_Up_60x.tif',
       ('20261022', 'Cont_Down'): 'wh6/x60_raw/Cont_Down_60x.tif', ('20261022', 'Cont_Up'): 'wh6/x60_raw/Cont_Up_60x.tif'}

def prep(img, valid, sigma=12):
    x = np.log1p(np.clip(img, 0, None).astype(np.float32)); x[~valid] = np.nan
    m = np.nanmean(x); x = np.where(np.isnan(x), m, x)
    hp = x - cv2.GaussianBlur(x, (0, 0), sigma); hp[~valid] = 0
    s = hp[valid].std() + 1e-6; return (hp / s).astype(np.float32)

def register(A60, PH20, valid20, nchunk=5):
    """chunked registration: each of nchunk column blocks of the 60x mosaic is matched independently (scale + translation).
    Returns list of dict(x_start, x_end, scale, x0, y0, score) in 60x column coordinates -> 20x placement, and the global median scale."""
    I = prep(PH20, valid20); vfull = ndi.binary_erosion(A60 > 0, iterations=6); Wm = A60.shape[1]; bounds = np.linspace(0, Wm, nchunk + 1).astype(int)
    chunks = []
    for ci in range(nchunk):
        a, b = bounds[ci], bounds[ci + 1]; B = A60[:, a:b]; vb = vfull[:, a:b]; best = None
        for scale in SCALES:
            h, w = int(round(B.shape[0] / scale)), int(round(B.shape[1] / scale))
            t = cv2.resize(B.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA); tv = cv2.resize(vb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if tv.mean() < 0.2 or h >= I.shape[0] or w >= I.shape[1]: continue
            T = prep(t, tv); res = cv2.matchTemplate(I, T, cv2.TM_CCORR_NORMED, mask=tv.astype(np.float32)); res = np.where(np.isfinite(res) & (res <= 1.0), res, 0).astype(np.float32); _, mx, _, loc = cv2.minMaxLoc(res)
            if best is None or mx > best['score']: best = dict(x_start=int(a), x_end=int(b), scale=scale, x0=int(loc[0]), y0=int(loc[1]), score=float(mx), h=h, w=w)
        if best is None: best = dict(x_start=int(a), x_end=int(b), scale=3.0, x0=0, y0=0, score=0.0, h=0, w=0)
        chunks.append(best); print(f'   chunk {ci}: score {best["score"]:.2f} scale {best["scale"]} x0 {best["x0"]} y0 {best["y0"]}', flush=True)
    # consensus rigid placement from good chunks
    good = [c for c in chunks if c['score'] >= 0.35]
    if good:
        sc = float(np.median([c['scale'] for c in good])); X0 = float(np.median([c['x0'] - c['x_start'] / sc for c in good])); Y0 = float(np.median([c['y0'] for c in good]))
        for c in chunks:
            if c['score'] >= 0.35:
                c['resid_x'] = c['x0'] - c['x_start'] / sc - X0; c['resid_y'] = c['y0'] - Y0; c['consensus'] = True   # own placement kept (piecewise)
            else:
                c['resid_x'] = None; c['resid_y'] = None
                c['scale'] = sc; c['x0'] = int(round(X0 + c['x_start'] / sc)); c['y0'] = int(round(Y0)); c['h'] = int(round(A60.shape[0] / sc)); c['w'] = int(round((c['x_end'] - c['x_start']) / sc)); c['consensus'] = True
        print(f'   consensus: scale {sc} X0 {X0:.0f} Y0 {Y0:.0f}; residuals x {[round(c["resid_x"]) for c in chunks if c["resid_x"] is not None]} y {[round(c["resid_y"]) for c in chunks if c["resid_y"] is not None]}', flush=True)
    return chunks

def coverage_mask(A60, chunks, H, W):
    vfull = ndi.binary_erosion(A60 > 0, iterations=6); cov = np.zeros((H, W), bool)
    for c in chunks:
        if not c.get('consensus'): continue
        vb = vfull[:, c['x_start']:c['x_end']]; tv = cv2.resize(vb.astype(np.uint8), (c['w'], c['h']), interpolation=cv2.INTER_NEAREST) > 0
        x0, y0, h, w = c['x0'], c['y0'], c['h'], c['w']
        ys, xs = slice(max(0, y0), min(H, y0 + h)), slice(max(0, x0), min(W, x0 + w))
        cov[ys, xs] |= tv[max(0, -y0):max(0, -y0) + (ys.stop - ys.start), max(0, -x0):max(0, -x0) + (xs.stop - xs.start)]
    return cov

rows = []; reg = {}
for exp, img, src, tidf, mstem, pdir, srcname in SETS:
    key = (exp, img)
    if key not in M60 or (filt and filt not in f'{exp}_{img}'): continue
    if src[0] == 'stack': a = tifffile.imread(src[1]); PH = a[1].astype(np.float32); del a
    else: PH = tifffile.imread(src[2]).astype(np.float32)
    cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32)
    cm = pd.read_csv(f'{pdir}/cell_measurements.csv'); cm = cm[cm.source_file == srcname]; cname = cm.image.iloc[0]
    H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1]); PH, cell = PH[:H, :W], cell[:H, :W]
    A60 = tifffile.imread(M60[key]); valid20 = PH > 0
    print(exp, img, flush=True); chunks = register(A60, PH, valid20)
    cov = coverage_mask(A60, chunks, H, W); dist_in = ndi.distance_transform_edt(cov) * PX20
    good = [c for c in chunks if c['score'] >= 0.35]
    reg[f'{exp}_{img}'] = dict(mosaic=M60[key], chunks=chunks, n_good_chunks=len(good), cov_area_um2=float(cov.sum() * PX20 ** 2), median_scale=float(np.median([c['scale'] for c in good])) if good else None)
    best = dict(score=float(np.mean([c['score'] for c in good])) if good else 0.0, scale=reg[f'{exp}_{img}']['median_scale'])
    sel = SEL[(SEL.experiment == exp) & (SEL.image == cname)]; objs = ndi.find_objects(cell)
    for _, s in sel.iterrows():
        lab = int(s.label); sl = objs[lab - 1]
        if sl is None: continue
        m = cell[sl] == lab; frac = float(cov[sl][m].mean()); dmin = float(dist_in[sl][m].min()); area = float(m.sum() * PX20 ** 2)
        rows.append(dict(experiment=exp, image=cname, raw=img, condition=s.condition, side=s.side, group=s.group, label=lab, area_um2=area, frac_in_60x=frac, min_margin_um=dmin,
                         fully_covered=bool(frac >= 0.999 and dmin >= 2.0), mostly_covered=bool(frac >= 0.9)))
    # check figure
    f = 4; small = cv2.resize(np.log1p(PH), (W // f, H // f), interpolation=cv2.INTER_AREA)
    fig, ax = plt.subplots(figsize=(14, 14 * H / W + 0.5)); ax.imshow(small, cmap='gray', vmin=np.percentile(small, 1), vmax=np.percentile(small, 99.7))
    ax.contour(cv2.resize(cov.astype(np.uint8), (W // f, H // f), interpolation=cv2.INTER_NEAREST), levels=[0.5], colors='cyan', linewidths=1.0)
    df = pd.DataFrame([r for r in rows if r['experiment'] == exp and r['image'] == cname])
    for _, r in df.iterrows():
        sl = objs[int(r.label) - 1]; m = (cell[sl] == int(r.label)).astype(np.uint8)
        cs = measure.find_contours(m, 0.5)
        col = 'lime' if r.fully_covered else ('yellow' if r.mostly_covered else ('orange' if r.frac_in_60x > 0 else 'red'))
        for c in cs: ax.plot((c[:, 1] + sl[1].start) / f, (c[:, 0] + sl[0].start) / f, color=col, lw=0.6)
    ax.set_title(f'{exp} {img}: 60x coverage (cyan), cells: green fully inside, yellow >=90 %, orange partial, red outside; mean chunk score {best["score"]:.2f}, median scale {best["scale"]}, good chunks {len(good)}/{len(chunks)}', fontsize=9)
    ax.set_axis_off(); fig.savefig(os.path.join(out, f'check_{exp}_{img}.png'), dpi=110, bbox_inches='tight'); plt.close(fig)
    # alignment check crop: 20x (magenta) vs resized 60x (green)
    if not good: continue
    c = good[len(good) // 2]; h, w, x0, y0 = c['h'], c['w'], c['x0'], c['y0']
    t = cv2.resize(A60[:, c['x_start']:c['x_end']].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    cx, cy = x0 + w // 2, y0 + h // 2; r = 300
    sub20 = PH[max(0, cy - r):cy + r, max(0, cx - r):cx + r]; sub60 = np.zeros_like(sub20)
    yy0, xx0 = max(0, cy - r) - y0, max(0, cx - r) - x0
    s60 = t[max(0, yy0):yy0 + sub20.shape[0], max(0, xx0):xx0 + sub20.shape[1]]
    sub60[:s60.shape[0], :s60.shape[1]] = s60
    def nrm(a): a = np.log1p(np.clip(a, 0, None)); lo, hi = np.percentile(a, 2), np.percentile(a, 99.5); return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    rgb = np.dstack([nrm(sub20), nrm(sub60), nrm(sub20)])
    plt.imsave(os.path.join(out, f'overlay_{exp}_{img}.png'), rgb)
    del PH, cell, A60
json.dump(reg, open(os.path.join(out, 'registration.json'), 'w'), indent=1)
D = pd.DataFrame(rows); D.to_csv(os.path.join(out, 'coverage_cells.csv'), index=False, float_format='%.4g')
S = D.groupby(['experiment', 'image', 'condition', 'side', 'group']).agg(n_selected=('label', 'size'), n_fully=('fully_covered', 'sum'), n_mostly=('mostly_covered', 'sum'), n_any=('frac_in_60x', lambda s: int((s > 0).sum()))).reset_index()
S.to_csv(os.path.join(out, 'coverage_summary.csv'), index=False); pd.set_option('display.width', 200); print(S.to_string())
print(D.groupby('group')[['fully_covered', 'mostly_covered']].sum(), D.groupby('group').size())
