"""QC for the edge-distance profiles: 60x crops with the fibre skeleton coloured by its angle to the local edge tangent
(orange < 30 deg = parallel to the edge, grey 30-60, blue > 60 = perpendicular) and iso-distance lines at 2, 5, 10 um.
Usage: python wh_edgeprofile_qc.py <out_png>"""
import os, sys, numpy as np, tifffile
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
PX60 = 0.275 * 20 / 60
out = sys.argv[1]
SETS = [('wh3/x60_raw', 'wh4/edge60_0919', 'THzOFF_Up_60x', '0919 THz なし'), ('wh3/x60_raw', 'wh4/edge60_0919', 'THzON_Up_60x', '0919 THz あり'),
        ('wh2/x60_raw', 'wh4/edge60_0914', 'THzOFF_Down_60x', '0914 THz なし'), ('wh2/x60_raw', 'wh4/edge60_0914', 'THzON_Down_60x', '0914 THz あり')]
rng = np.random.default_rng(3)
fig, axes = plt.subplots(4, 4, figsize=(22, 15))
for r, (sdir, edir, img, lab) in enumerate(SETS):
    A = tifffile.imread(os.path.join(sdir, img + '.tif')).astype(float)
    z = np.load(os.path.join(sdir, 'filopodia_analysis', f'{img}_filo.npz')); edge, sheet = z['edge'], z['sheet']
    sk = np.load(os.path.join(sdir, 'branch_analysis', f'{img}_junctions.npz'))['skel']
    e = np.load(os.path.join(edir, f'{img}_edgeprof.npz')); dlt, dm = e['delta'].astype(float), e['dist_um'].astype(float)
    ey, ex = np.where(edge); order = np.argsort(ex); picks = order[np.linspace(len(order) * 0.1, len(order) * 0.9, 4).astype(int)]
    h, w = int(28 / PX60), int(40 / PX60)
    for c, i in enumerate(picks):
        cy, cx = int(ey[i]), int(ex[i])
        # put the sheet side in the middle: shift the window towards the sheet
        ys = np.where(sheet[max(cy - h, 0):cy + h, cx])[0]; up = (ys + max(cy - h, 0) < cy).mean() > 0.5 if len(ys) else True
        y0 = max(cy - int(h * 0.75), 0) if up else max(cy - int(h * 0.25), 0); x0 = max(cx - w // 2, 0)
        crop = A[y0:y0 + h, x0:x0 + w]; lo, hi = np.percentile(crop, [1, 99.7]); ax = axes[r, c]
        ax.imshow(np.clip((crop - lo) / (hi - lo), 0, 1), cmap='gray', interpolation='nearest')
        s = sk[y0:y0 + h, x0:x0 + w]; d = dlt[y0:y0 + h, x0:x0 + w]
        for sel, col in [((d < 30), '#ff8c1a'), ((d >= 30) & (d <= 60), '#9a9a9a'), ((d > 60), '#3b8cff')]:
            yy, xx = np.where(s & sel); ax.scatter(xx, yy, s=1.2, c=col, marker='s', linewidths=0, alpha=0.9)
        ax.contour(dm[y0:y0 + h, x0:x0 + w] * (sheet[y0:y0 + h, x0:x0 + w]), levels=[2, 5, 10], colors=['#ffffff', '#d0d0d0', '#a0a0a0'], linewidths=0.6, linestyles='dotted')
        yy, xx = np.where(edge[y0:y0 + h, x0:x0 + w]); ax.scatter(xx, yy, s=0.4, c='cyan', linewidths=0, alpha=0.6)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'{lab}  縁に沿った位置 {cx * PX60:.0f} µm  ({w * PX60:.0f}×{h * PX60:.0f} µm)', fontsize=9.5, loc='left')
handles = [Line2D([], [], marker='s', ls='', color='#ff8c1a', label='骨格: 縁に平行 (<30°)'), Line2D([], [], marker='s', ls='', color='#9a9a9a', label='30–60°'),
           Line2D([], [], marker='s', ls='', color='#3b8cff', label='縁に垂直 (>60°)'), Line2D([], [], ls=':', color='white', label='縁から 2 / 5 / 10 µm'), Line2D([], [], marker='s', ls='', color='cyan', label='自由端')]
fig.legend(handles=handles, loc='upper right', ncol=5, frameon=False, fontsize=10)
fig.suptitle('60x 自由端付近の F-actin と線維骨格の向き (局所の縁の接線に対する角度)', x=0.01, ha='left', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out, dpi=100)
