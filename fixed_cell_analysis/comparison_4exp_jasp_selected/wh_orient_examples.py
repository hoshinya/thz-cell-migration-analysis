import os, sys, numpy as np, pandas as pd, tifffile, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
PX60 = 0.275 * 20 / 60; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
def crop_and_map(name, exp_src, step=12):
    A = tifffile.imread(f'{exp_src}/{name}.tif').astype(np.float32); valid = morphology.binary_erosion(A > 0, morphology.disk(6))
    As = filters.gaussian(A, 4, preserve_range=True); thr = np.exp(filters.threshold_otsu(np.log1p(As[valid]))); sheet = (As > thr) & valid; del As
    sheet = morphology.remove_small_objects(sheet, 20000); sheet = morphology.remove_small_holes(sheet, 5000)
    bg_all = measure.label((~sheet) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; wound = bg_all == sizes.argmax()
    B = np.clip(A - np.median(A[wound]), 0, None); edge = morphology.dilation(wound, morphology.disk(2)) & sheet
    din = ndi.distance_transform_edt(sheet) * PX60; Ie = float(np.median(B[sheet & (din <= 2)]))
    dm = ndi.distance_transform_edt(~edge) * PX60
    Is = filters.gaussian(B, 1.5, preserve_range=True) - filters.gaussian(B, 8.0, preserve_range=True); Iy = ndi.sobel(Is, axis=0); Ix = ndi.sobel(Is, axis=1); del Is
    Jyy = filters.gaussian(Iy * Iy, 16.0); Jxx = filters.gaussian(Ix * Ix, 16.0); Jyx = filters.gaussian(Iy * Ix, 16.0)
    coh = np.sqrt((Jyy - Jxx) ** 2 + 4 * Jyx ** 2) / (Jyy + Jxx + 1e-12)
    lam = sheet & (dm >= 2) & (dm < 10); W = int(30 / PX60); ey, ex = np.where(edge); segs = np.unique(np.floor(ex * PX60 / 50).astype(int)); cands = []
    for s_ in segs:
        x0 = int(s_ * 50 / PX60) + (int(50 / PX60) - W) // 2
        if x0 < 0 or x0 + W > A.shape[1]: continue
        ey2 = np.where(edge[:, x0:x0 + W])[0]
        if len(ey2) < W // 2: continue
        yc = int(np.median(ey2)); wb = wound[:, x0:x0 + W][min(yc + 20, A.shape[0] - 1):].mean() > wound[:, x0:x0 + W][:max(yc - 20, 1)].mean()
        y0 = yc - W + 12 if wb else yc - 12; y0 = max(0, min(y0, A.shape[0] - W)); sl = (slice(y0, y0 + W), slice(x0, x0 + W))
        if not valid[sl].all() or not (0.55 < sheet[sl].mean() < 0.9) or lam[sl].sum() < 3000: continue
        if (np.percentile(ey2, 90) - np.percentile(ey2, 10)) > W * 0.6: continue   # avoid strongly tilted edges
        cands.append((s_, float(coh[sl][lam[sl]].mean()), sl, wb))
    if not cands:   # fall back: drop the straightness criterion
        for s_ in segs:
            x0 = int(s_ * 50 / PX60) + (int(50 / PX60) - W) // 2
            if x0 < 0 or x0 + W > A.shape[1]: continue
            ey2 = np.where(edge[:, x0:x0 + W])[0]
            if len(ey2) < W // 2: continue
            yc = int(np.median(ey2)); wb = wound[:, x0:x0 + W][min(yc + 20, A.shape[0] - 1):].mean() > wound[:, x0:x0 + W][:max(yc - 20, 1)].mean()
            y0 = yc - W + 12 if wb else yc - 12; y0 = max(0, min(y0, A.shape[0] - W)); sl = (slice(y0, y0 + W), slice(x0, x0 + W))
            if not valid[sl].all() or not (0.55 < sheet[sl].mean() < 0.9) or lam[sl].sum() < 3000: continue
            cands.append((s_, float(coh[sl][lam[sl]].mean()), sl, wb))
    print(name, 'candidates', len(cands))
    med = np.median([c[1] for c in cands]); cands = sorted(cands, key=lambda c: abs(c[1] - med)); crop_and_map.alt = cands[1:3]; s_, cl, sl, wb = cands[0]
    return cands, dict(B=B, sheet=sheet, edge=edge, Jyy=Jyy, Jxx=Jxx, Jyx=Jyx, Ie=Ie, W=W)
    g = B[sl]; grey = np.clip(g / (Ie * 2.5), 0, 1) ** 0.6
    if not wb: grey = grey[::-1]; flip = True
    else: flip = False
    # orientation glyphs: mean tensor per step x step window
    gl = []
    for yy in range(0, W - step + 1, step):
        for xx in range(0, W - step + 1, step):
            w = (slice(sl[0].start + yy, sl[0].start + yy + step), slice(sl[1].start + xx, sl[1].start + xx + step))
            if sheet[w].mean() < 0.8: continue
            py, px_ = sl[0].start + yy + step // 2, sl[1].start + xx + step // 2
            jyy, jxx, jyx = Jyy[py, px_], Jxx[py, px_], Jyx[py, px_]; c = np.sqrt((jyy - jxx) ** 2 + 4 * jyx ** 2) / (jyy + jxx + 1e-12)
            psi = 0.5 * np.arctan2(2 * jyx, jyy - jxx) + np.pi / 2      # fibre direction (row-axis angle)
            cy, cx = yy + step / 2, xx + step / 2
            if flip: cy = W - cy; psi = -psi
            L = step * 0.55 * (0.3 + c); gl.append((cx - L * np.sin(psi), cy - L * np.cos(psi), cx + L * np.sin(psi), cy + L * np.cos(psi), c))
    ed = edge[sl]; ed = ed[::-1] if flip else ed
    return grey, gl, ed, dict(segment=int(s_), x0=int(sl[1].start), y0=int(sl[0].start), flipped_vertically=bool(flip), Ie=Ie, coh_lam=cl)

def render(name, cond, cand, ctx, tag, step=12):
    s_, cl, sl, wb = cand; B, sheet, edge, Jyy, Jxx, Jyx, Ie, W = [ctx[k] for k in ['B', 'sheet', 'edge', 'Jyy', 'Jxx', 'Jyx', 'Ie', 'W']]
    grey = np.clip(B[sl] / (Ie * 2.5), 0, 1) ** 0.6; flip = not wb
    if flip: grey = grey[::-1]
    gl = []
    for yy in range(0, W - step + 1, step):
        for xx in range(0, W - step + 1, step):
            w = (slice(sl[0].start + yy, sl[0].start + yy + step), slice(sl[1].start + xx, sl[1].start + xx + step))
            if sheet[w].mean() < 0.8: continue
            py, px_ = sl[0].start + yy + step // 2, sl[1].start + xx + step // 2
            jyy, jxx, jyx = Jyy[py, px_], Jxx[py, px_], Jyx[py, px_]; c = np.sqrt((jyy - jxx) ** 2 + 4 * jyx ** 2) / (jyy + jxx + 1e-12)
            psi = 0.5 * np.arctan2(2 * jyx, jyy - jxx) + np.pi / 2; cy, cx = yy + step / 2, xx + step / 2
            if flip: cy = W - cy; psi = -psi
            L = step * 0.55 * (0.3 + c); gl.append((cx - L * np.sin(psi), cy - L * np.cos(psi), cx + L * np.sin(psi), cy + L * np.cos(psi), c))
    ed = edge[sl]; ed = ed[::-1] if flip else ed; yy_, xx_ = np.where(ed); h, w_ = grey.shape
    for kind, draw in [('grey', False), ('orientation', True)]:
        f2 = plt.figure(figsize=(w_ / 100, h / 100), dpi=100); a2 = f2.add_axes([0, 0, 1, 1]); a2.set_axis_off(); a2.imshow(grey, cmap='gray', vmin=0, vmax=1, alpha=(0.75 if draw else 1))
        if draw:
            a2.scatter(xx_, yy_, s=0.3, color='#00e5ff')
            for x1, y1, x2, y2, c in gl: a2.plot([x1, x2], [y1, y2], color=plt.cm.autumn(1 - min(c * 1.4, 1)), lw=1.6)
        a2.plot([w_ - 10 / PX60 - 8, w_ - 8], [h - 12] * 2, color='w', lw=3); a2.set_xlim(-0.5, w_ - 0.5); a2.set_ylim(h - 0.5, -0.5)
        f2.savefig(os.path.join(out, f'{cond}_{name}_cand{tag}_{kind}.png'), dpi=300); plt.close(f2)
    raw = tifffile.imread(f'wh6/x60_raw/{name}.tif')[sl]; tifffile.imwrite(os.path.join(out, f'{cond}_{name}_cand{tag}_raw16bit.tif'), raw[::-1] if flip else raw)
    return dict(candidate=tag, segment=int(s_), x0=int(sl[1].start), y0=int(sl[0].start), flipped_vertically=bool(flip), edge_brightness=Ie, lamella_coherency=float(cl), display='(counts-bg)/(2.5 x edge brightness), gamma 0.6; scale bar 10 um', orientation='structure tensor on band-pass (sigma 1.5-8 px) image, integration sigma 16 px = 1.5 um, glyph grid 12 px = 1.1 um')
info = {}
for name, cond in [('Cont_Up_60x', 'woTHz'), ('THz_Up_60x', 'withTHz')]:
    cands, ctx = crop_and_map(name, 'wh6/x60_raw'); info[name] = [render(name, cond, c, ctx, i + 1) for i, c in enumerate(cands[:3])]
    print(name, [(d['candidate'], d['segment'], round(d['lamella_coherency'], 3)) for d in info[name]])
json.dump(info, open(os.path.join(out, 'orientation_example_crops.json'), 'w'), indent=1)
