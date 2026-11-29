"""Illustration of the filopodia count on 60x phalloidin montages (1022: Cont_Up vs THz_Up).
For each image the 50-um edge bin whose tips/100 um is closest to the image median is shown (representative, not the best-looking one).
Panels: raw phalloidin (same display range for both conditions, gamma 0.6) | overlay: sheet outline (cyan), 0-15 um search band limit
(dashed), detected filopodia skeletons (yellow), tips (red) | 15 x 15 um zoom. Usage: python wh_filo_example.py <out dir>"""
import os, sys, numpy as np, pandas as pd, tifffile
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi
from skimage import measure, morphology
sys.path.insert(0, 'wh'); from wh_filopodia import count_tips
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10})
PX = 0.275 * 20 / 60; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
SRC = 'wh6/x60_raw'; IMGS = [('Cont_Up_60x', 'THz なし (1022 Cont, Up)'), ('THz_Up_60x', 'THz あり (1022 THz, Up)')]
BINS = pd.read_csv(f'{SRC}/filopodia_analysis/filopodia_per_50um_bin.csv')
W_UM, H_UM, Z_UM = 60, 40, 15; W, H, Z = int(W_UM / PX), int(H_UM / PX), int(Z_UM / PX)
crops = []
for name, title in IMGS:
    A = tifffile.imread(f'{SRC}/{name}.tif').astype(np.float32); z = np.load(f'{SRC}/filopodia_analysis/{name}_filo.npz')
    sheet, edge, fil, band, wound = z['sheet'], z['edge'], z['fil'], z['band'], z['wound']
    dsheet = ndi.distance_transform_edt(~sheet); rim = (dsheet <= 4) & ~sheet; tips = count_tips(fil, rim)
    b = BINS[BINS.image == name].copy(); b = b[b.edge_len_um > 80]; med = b.per_100um.median(); cand = b.iloc[(b.per_100um - med).abs().argsort().iloc[:3]]; bi = int(cand.sort_values('edge_len_um').iloc[0].bin)
    x0 = int(bi * 50 / PX) - (W - int(50 / PX)) // 2; x0 = max(0, min(x0, A.shape[1] - W))
    ey, ex = np.where(edge[:, x0:x0 + W]); yc = int(np.median(ey)); y0 = max(0, min(yc - H // 2, A.shape[0] - H))
    # outside the sheet is where the wound is: shift the window so that ~60 % of the height is on the wound side
    wound_below = wound[y0:y0 + H, x0:x0 + W][H // 2:].mean() > wound[y0:y0 + H, x0:x0 + W][:H // 2].mean()
    y0 = max(0, min(yc - int(H * (0.4 if wound_below else 0.6)), A.shape[0] - H))
    sl = (slice(y0, y0 + H), slice(x0, x0 + W)); bg = float(np.median(A[wound]))
    n_tips = int(tips[sl].sum()); L_edge = float(edge[sl].sum() * PX)
    crops.append(dict(name=name, title=title, A=A[sl] - bg, sheet=sheet[sl], edge=edge[sl], fil=fil[sl], tips=tips[sl], band=band[sl], n_tips=n_tips, L=L_edge, bin=bi, x0=x0, y0=y0, img_per100=float(BINS[BINS.image == name].n_tips.sum() / BINS[BINS.image == name].edge_len_um.sum() * 100), wound_below=wound_below))
    print(name, 'bin', bi, 'tips in crop', n_tips, 'edge um', round(L_edge, 1), 'per 100 um', round(n_tips / L_edge * 100, 1), 'image', round(crops[-1]['img_per100'], 1))
vmax = 400.0; gam = 0.7   # counts above the wound background; filopodia are 130-230 counts, the sheet (>500) saturates
def show(ax, c, overlay, zoom=None):
    img = np.clip(c['A'] / vmax, 0, 1) ** gam
    if zoom is not None: (zy, zx) = zoom; sl = (slice(zy, zy + Z), slice(zx, zx + Z))
    else: sl = (slice(None), slice(None))
    ax.imshow(img[sl], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    if overlay:
        ol = np.zeros(img[sl].shape + (4,), np.float32)
        outline = c['edge'][sl]; ol[outline] = (0, 0.9, 1, 0.9)
        bl = (ndi.distance_transform_edt(~c['sheet'])[sl] * PX); lim = (bl > 14.7) & (bl <= 15.3) & ~c['sheet'][sl]; ol[lim] = (1, 1, 1, 0.35)
        fk = morphology.dilation(c['fil'][sl], morphology.disk(1 if zoom is None else 0)); ol[fk] = (1, 0.85, 0, 1)
        ax.imshow(ol, interpolation='nearest')
        ty, tx = np.where(c['tips'][sl]); ax.scatter(tx, ty, s=(26 if zoom is None else 90), facecolors='none', edgecolors='#ff2d2d', linewidths=(1.0 if zoom is None else 1.6))
    L = 10 if zoom is None else 5; ax.plot([img[sl].shape[1] - L / PX - 10, img[sl].shape[1] - 10], [img[sl].shape[0] - 14] * 2, color='w', lw=3); ax.text(img[sl].shape[1] - 10, img[sl].shape[0] - 22, f'{L} µm', color='w', ha='right', va='bottom', fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
fig, axes = plt.subplots(2, 3, figsize=(16, 7.2), gridspec_kw=dict(width_ratios=[W, W, int(W * 0.62)]))
for r, c in enumerate(crops):
    show(axes[r, 0], c, False); axes[r, 0].set_title(f'{c["title"]}: phalloidin 60x, 60 × 40 µm, 区間 #{c["bin"]}', fontsize=9.5, loc='left')
    show(axes[r, 1], c, True); axes[r, 1].set_title(f'検出: tips {c["n_tips"]} / 縁 {c["L"]:.0f} µm = {c["n_tips"] / c["L"] * 100:.1f} /100 µm (画像全体 {c["img_per100"]:.1f})', fontsize=9.5, loc='left')
    # zoom: the 15 x 15 um window with the most tips, placed across the edge
    best, bz = -1, (0, 0)
    for zx in range(0, W - Z, Z // 3):
        ey = np.where(c['edge'][:, zx:zx + Z])[0]
        if len(ey) == 0: continue
        zy = int(np.median(ey)) - (int(Z * 0.3) if c['wound_below'] else int(Z * 0.7)); zy = max(0, min(zy, H - Z))
        n = int(c['tips'][zy:zy + Z, zx:zx + Z].sum())
        if n > best: best, bz = n, (zy, zx)
    show(axes[r, 2], c, True, zoom=bz); axes[r, 2].set_title(f'白破線枠の拡大 15 × 15 µm (tips {best})', fontsize=9.5, loc='left')
    axes[r, 1].add_patch(Rectangle((bz[1], bz[0]), Z, Z, fill=False, ec='w', lw=1, ls='--'))
fig.suptitle('フィロポディアの数え方: シートの輪郭 (シアン) の外側 0–15 µm (白破線 = 15 µm) で細い尾根 (Sato フィルタ, σ 0.15–0.25 µm) を検出し、輪郭に接し長さ ≥ 1 µm の骨格 (黄) を採用。'
             '骨格の先端 (赤丸) を tip として数え、縁 100 µm あたりの tips 数を指標とする。\n表示は背景差引き後 0–400 カウント (2 条件で同じ; シート内部 > 500 は飽和)。各条件とも、tips/100 µm が画像の中央値に近い 50 µm 区間を例として選んだ。', x=0.01, ha='left', fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(out, 'fig21_filopodia_example_1022.png'), dpi=170)
