"""QC crops for the junction analysis: phalloidin image with fibre skeleton (green) and junctions (Y yellow, X magenta).
Usage: python wh_branch_qc.py <out_dir>"""
import os, sys, numpy as np, pandas as pd, tifffile
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import ndimage as ndi
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
out = sys.argv[1]
def show(ax, img, sk, jl, J, y0, x0, h, w, px, title):
    crop = img[y0:y0 + h, x0:x0 + w].astype(float); lo, hi = np.percentile(crop, [1, 99.7])
    ax.imshow(np.clip((crop - lo) / (hi - lo), 0, 1), cmap='gray', interpolation='nearest')
    ys, xs = np.where(sk[y0:y0 + h, x0:x0 + w]); ax.scatter(xs, ys, s=0.6, c='#3ddc84', marker='s', linewidths=0)
    j = J[(J.y >= y0) & (J.y < y0 + h) & (J.x >= x0) & (J.x < x0 + w)]
    for deg, c, lab in [(3, '#ffd400', 'Y (3 本)'), (4, '#ff3fd0', 'X (≥4 本)')]:
        jj = j[(j.degree == 3)] if deg == 3 else j[j.degree >= 4]
        ax.scatter(jj.x - x0, jj.y - y0, s=18, facecolors='none', edgecolors=c, linewidths=0.9, label=f'{lab}: {len(jj)}')
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_xticks([]); ax.set_yticks([]); ax.legend(fontsize=8, loc='lower right', frameon=True, framealpha=0.7)
    ax.set_title(f'{title}  ({w * px:.0f}×{h * px:.0f} µm)', fontsize=9.5, loc='left')
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
# 20x: an edge cell region in 0919 woTHz_Up and withTHz_Up
for ax, (sdir, img, cond) in zip(axes[0], [('wh3/stacks', 'woTHz_Up', 'THz なし'), ('wh3/stacks', 'withTHz_Up', 'THz あり')]):
    src = [f for f in sorted(os.listdir(sdir)) if f.endswith('_raw16bit.tif') and (('OFF' in f) == (cond == 'THz なし'))][0] if 'Up' not in img else [f for f in sorted(os.listdir(sdir)) if f.endswith('Up_raw16bit.tif') and (('OFF' in f) == (cond == 'THz なし'))][0]
    A = tifffile.imread(os.path.join(sdir, src))[1]
    z = np.load(os.path.join(sdir, 'branch_analysis', f'{img}_junctions.npz')); sk, jl = z['skel'], z['junction_labels']
    J = pd.read_csv(os.path.join(sdir, 'branch_analysis', 'junctions.csv')); J = J[J.image == img]
    lab = np.load(os.path.join(sdir.replace('stacks', 'stacks_tiles'), 'polarity_analysis_cellpose', f'{img}_labels.npz'))['cell']
    cm = pd.read_csv(os.path.join(sdir.replace('stacks', 'stacks_tiles'), 'polarity_analysis_cellpose', 'cell_measurements.csv'))
    e = cm[(cm.image == img) & cm.leading_edge & ~cm.touches_border].sort_values('area_um2', ascending=False).iloc[len(cm) // 200]
    cy, cx = int(e.cy_px), int(e.cx_px); h = w = 400
    show(ax, A, sk, jl, J, max(cy - h // 2, 0), max(cx - w // 2, 0), h, w, 0.275, f'20x 0919 {cond} {img} 先端付近')
# 60x: edge region of 0919 OFF/ON Up
for ax, (sdir, img, cond) in zip(axes[1], [('wh3/x60_raw', 'THzOFF_Up_60x', 'THz なし'), ('wh3/x60_raw', 'THzON_Up_60x', 'THz あり')]):
    A = tifffile.imread(os.path.join(sdir, img + '.tif'))
    z = np.load(os.path.join(sdir, 'branch_analysis', f'{img}_junctions.npz')); sk, jl = z['skel'], z['junction_labels']
    zz = np.load(os.path.join(sdir, 'filopodia_analysis', f'{img}_filo.npz')); edge = zz['edge']
    # junction table for 60x is not saved per image -> derive from label image
    from skimage import measure
    props = measure.regionprops(jl); K8 = np.ones((3, 3), np.uint8); rows = []
    ey, ex = np.where(edge); xc = int(np.median(ex)); yc = int(np.median(ey[np.abs(ex - xc) < 200]))
    h, w = 700, 900; y0, x0 = max(yc - 450, 0), max(xc - w // 2, 0)
    for p in props:
        if not (y0 <= p.centroid[0] < y0 + h and x0 <= p.centroid[1] < x0 + w): continue
        a, b, c, d = p.bbox; a, b = max(a - 2, 0), max(b - 2, 0); c, d = min(c + 2, sk.shape[0]), min(d + 2, sk.shape[1])
        cc = jl[a:c, b:d] == p.label; ring = ndi.binary_dilation(cc, K8) & ~cc & sk[a:c, b:d]
        rows.append(dict(y=p.centroid[0], x=p.centroid[1], degree=measure.label(ring, connectivity=2).max()))
    J = pd.DataFrame(rows) if rows else pd.DataFrame(columns=['y', 'x', 'degree'])
    show(ax, A, sk, jl, J, y0, x0, h, w, 0.0917, f'60x 0919 {cond} {img} 自由端付近 (0–60 µm 帯のみ検出)')
fig.suptitle('分岐・交差点検出の QC: 緑 = 線維骨格, 黄 = Y 型 (3 本), マゼンタ = X 型 (4 本以上)', x=0.01, ha='left', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(out, 'fig16c_branches_qc.png'), dpi=110)
