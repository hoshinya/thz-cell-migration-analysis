"""Block-level analysis of Cellpose cell-mask coverage in the sheet interior (> 30 um from the wound), all 18 images of Exp. 1-4.
Blocks of 160 x 160 px (44 um) completely inside the interior; per block: fraction covered by cell masks, nucleus density (centroids per mm2),
and a focus/sharpness measure of the phalloidin image (std of the Laplacian of Gaussian, sigma 1.5 px, divided by the block median above background).
Output: mask_blocks.csv, qc_mask_blocks.png (scatter) and qc_mask_maps.png (whole-image coverage maps for 6 images)."""
import os, sys, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi, stats
from skimage import measure, morphology
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location('mc', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wh_maskcheck.py'))
src = open(spec.origin).read(); SETS_CODE = src[src.index('SETS = []'):src.index('rows = []')]
PX = 0.275; O = '/mnt/user-data/outputs/raw_tiles'; U = '/mnt/user-data/uploads/Actin Imaging analysis'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wh'))
from wh_polarity import sheet_mask
exec(SETS_CODE)
B = 160; rows = []; maps = {}
SHOW = [('Exp2 (0914)', 'THzOFF_Up'), ('Exp2 (0914)', 'THzON_Down'), ('Exp3 (0919)', 'THzOFF_Down'), ('Exp4 (1022)', 'Cont_Up'), ('Exp4 (1022)', 'THz_Down'), ('Exp4 (1022)', 'Jasp_Down')]
for exp, img, s, mstem in SETS:
    if s[0] == 'stack': a = tifffile.imread(s[1]); HO, PH = a[0].astype(np.float32), a[1].astype(np.float32)
    else: HO = tifffile.imread(s[1]).astype(np.float32); PH = tifffile.imread(s[2]).astype(np.float32)
    cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32); nuc = tifffile.imread(mstem + '_cp_nuclei.tif').astype(np.int32)
    H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1]); HO, PH, cell, nuc = HO[:H, :W], PH[:H, :W], cell[:H, :W], nuc[:H, :W]
    valid = ~((HO == 0) & (PH == 0)); valid = morphology.binary_erosion(valid, morphology.disk(5))
    lo, hi = np.percentile(PH[valid], [1, 99.9]); G = np.clip((PH - lo) / (hi - lo + 1e-6), 0, 1) * 255
    sheet = sheet_mask(G, valid) | (cell > 0)
    lab, _ = ndi.label((~sheet) & valid); sz = np.bincount(lab.ravel()); sz[0] = 0; wound = lab == sz.argmax()
    bgv = float(np.median(PH[wound]))
    interior = sheet & (ndi.distance_transform_edt(~wound) * PX > 30) & (ndi.distance_transform_edt(valid) * PX > 30)
    cen = np.array([p.centroid for p in measure.regionprops(nuc)]).astype(int)
    cmap_ = np.zeros((H, W), np.uint8); cmap_[cen[:, 0], cen[:, 1]] = 1
    LoG = ndi.gaussian_laplace(PH, 1.5)
    for y in range(0, H - B, B):
        for x in range(0, W - B, B):
            sl = (slice(y, y + B), slice(x, x + B))
            if interior[sl].mean() < 0.99: continue
            sig = float(np.median(PH[sl]) - bgv)
            rows.append(dict(experiment=exp, image=img, y=y, x=x, coverage=float((cell[sl] > 0).mean()), nuclei_per_mm2=float(cmap_[sl].sum() / (B * B * PX ** 2) * 1e6),
                             focus=float(LoG[sl].std() / max(sig, 1.0)), signal=sig))
    if (exp, img) in SHOW: maps[(exp, img)] = (PH[::4, ::4], (cell > 0)[::4, ::4], interior[::4, ::4])
    print(exp, img, 'blocks', sum(1 for r in rows if r['image'] == img and r['experiment'] == exp), flush=True)
D = pd.DataFrame(rows); out = sys.argv[1]; D.to_csv(os.path.join(out, 'mask_blocks.csv'), index=False, float_format='%.4g')
pd.set_option('display.width', 250)
res = []
for exp, g in D.groupby('experiment'):
    for v in ['nuclei_per_mm2', 'focus', 'signal']:
        r = stats.spearmanr(g[v], g.coverage); res.append(dict(experiment=exp, variable=v, n_blocks=len(g), rho=r.statistic, p=r.pvalue))
r = stats.spearmanr(D.nuclei_per_mm2, D.coverage); res.append(dict(experiment='all', variable='nuclei_per_mm2', n_blocks=len(D), rho=r.statistic, p=r.pvalue))
r = stats.spearmanr(D.focus, D.coverage); res.append(dict(experiment='all', variable='focus', n_blocks=len(D), rho=r.statistic, p=r.pvalue))
R = pd.DataFrame(res); R.to_csv(os.path.join(out, 'mask_blocks_corr.csv'), index=False, float_format='%.4g'); print(R.round(3).to_string())
# coverage in density bins, per experiment
D['dbin'] = pd.cut(D.nuclei_per_mm2, [0, 400, 700, 1000, 1300, 1600, 3000])
print(D.groupby(['dbin', 'experiment'], observed=True).coverage.agg(['size', 'median']).unstack('experiment').round(2).to_string())
COL = {'Exp1 (0910)': '#6c757d', 'Exp2 (0914)': '#2a9d8f', 'Exp3 (0919)': '#9b5de5', 'Exp4 (1022)': '#e07a1f'}
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for exp, g in D.groupby('experiment'):
    axes[0].scatter(g.nuclei_per_mm2 + np.random.default_rng(0).uniform(-40, 40, len(g)), g.coverage, s=6, alpha=0.35, color=COL[exp], label=exp)
    axes[1].scatter(g.focus, g.coverage, s=6, alpha=0.35, color=COL[exp], label=exp)
    gg = g.groupby('dbin', observed=True).agg(d=('nuclei_per_mm2', 'median'), c=('coverage', 'median'), n=('coverage', 'size')); gg = gg[gg.n >= 15]
    axes[0].plot(gg.d, gg.c, '-o', color=COL[exp], lw=2, ms=6)
axes[0].set_xlabel('核密度 (個/mm², 44 µm ブロック)'); axes[0].set_ylabel('ブロック内の細胞マスク被覆率'); axes[0].set_title('被覆率 vs 核密度（線 = 密度区間ごとの中央値）', loc='left', fontsize=10)
axes[1].set_xscale('log'); axes[1].set_xlabel('鮮明度 (LoG σ1.5 の標準偏差 / 背景差引き中央値, 対数)'); axes[1].set_title('被覆率 vs 画像の鮮明度', loc='left', fontsize=10)
for ax in axes: ax.set_ylim(0, 1.02); ax.legend(fontsize=8, frameon=False, markerscale=3)
fig.suptitle('シート内部（創傷から 30 µm 以上）を 44 µm 四方のブロックに分けた Cellpose 細胞マスクの被覆率', x=0.01, ha='left', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(out, 'qc_mask_blocks.png'), dpi=110)
fig, axes = plt.subplots(len(SHOW), 1, figsize=(16, 3.4 * len(SHOW)))
for ax, key in zip(axes, SHOW):
    P, C, I = maps[key]; lo, hi = np.percentile(P[P > 0], [1, 99.5]); Pn = np.clip((P - lo) / (hi - lo), 0, 1)
    rgb = np.dstack([Pn, Pn, Pn]); rgb[C] = rgb[C] * 0.55 + np.array([0.0, 0.45, 0.9]) * 0.45; rgb[I & ~C] = rgb[I & ~C] * 0.6 + np.array([1.0, 0.3, 0.0]) * 0.4
    ax.imshow(rgb); ax.axis('off'); g = D[(D.experiment == key[0]) & (D.image == key[1])]
    ax.set_title(f'{key[0]} {key[1]}: 青 = 細胞マスク, 橙 = シート内部でマスクなし（ブロック被覆率中央値 {g.coverage.median():.2f}）', loc='left', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, 'qc_mask_maps.png'), dpi=70)
