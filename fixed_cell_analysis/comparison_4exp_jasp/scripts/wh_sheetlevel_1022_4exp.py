"""Mask-free check for 20261022: phalloidin signal over the whole sheet (no Cellpose cell masks), per tile.
Sheet = Otsu sheet mask from wh_polarity (labels.npz 'fg' | cell > 0), minus the 30-um band at the free edge; background = per-tile wound background
(polarity_analysis_cellpose/<img>_tile_backgrounds.csv). Hoechst = Cellpose nucleus masks (reliable). Output: sheet_level_1022.csv, fig18d_sheet_level.png
Usage: python wh_sheetlevel_1022.py <out_dir>"""
import os, sys, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi, stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
PX = 0.275; out = sys.argv[1]; P = 'wh6/stacks_tiles/polarity_analysis_cellpose'
NAME = {'Cont': 'woTHz', 'THz': 'withTHz', 'Jasp': 'Jasp'}; COL = {'Cont': '#2a78d6', 'THz': '#eb6834', 'Jasp': '#2a9d8f'}
rows = []
for c in ['Cont', 'THz', 'Jasp']:
    for s in ['Up', 'Down']:
        st = tifffile.imread(f'wh6/stacks_tiles/{c}_{s}_raw16bit.tif'); HO, PH = st[0].astype(np.float32), st[1].astype(np.float32)
        tid = tifffile.imread(f'wh6/stacks_tiles/{c}_{s}_raw16bit_tileid.tif'); tidH, tidP = tid[0], tid[1]
        lab = np.load(f'{P}/{NAME[c]}_{s}_labels.npz'); cell, nuc, fg = lab['cell'], lab['nuc'], lab['fg']
        nuc_cp = tifffile.imread(f'wh6/cellpose_masks/{c}_{s}_raw16bit_cp_nuclei.tif')
        valid = (PH > 0) & (HO > 0)
        sheet = (fg | (cell > 0)) & valid
        sheet = ndi.binary_opening(sheet, iterations=3)
        lab_s, n = ndi.label(sheet); sizes = np.bincount(lab_s.ravel()); sizes[0] = 0; sheet = lab_s == sizes.argmax()     # largest connected sheet
        wound = (~sheet) & valid; lab_w, n = ndi.label(wound); sizes = np.bincount(lab_w.ravel()); sizes[0] = 0; wound = lab_w == sizes.argmax()
        d_edge = ndi.distance_transform_edt(~wound) * PX
        interior = sheet & (d_edge > 30)                                           # follower region: > 30 um from the free edge
        edgeband = sheet & (d_edge <= 30)
        tb = pd.read_csv(f'{P}/{NAME[c]}_{s}_tile_backgrounds.csv')
        bgP = {int(r.tile): r.background for _, r in tb[tb.channel == 'actin'].iterrows()}; bgH = {int(r.tile): r.background for _, r in tb[tb.channel == 'hoechst'].iterrows()}
        cm = pd.read_csv(f'{P}/cell_measurements.csv'); cmi = cm[cm.source_file == f'{c}_{s}_raw16bit']
        gbP, gbH = cmi.background_actin.iloc[0], cmi.background_hoechst.iloc[0]
        for t in np.unique(tidP[sheet]):
            if t == 0: continue
            mP = interior & (tidP == t); mE = edgeband & (tidP == t)
            if mP.sum() < 20000: continue
            bp = bgP.get(int(t), gbP)
            # nuclei inside this tile region (Hoechst over Cellpose nuclei; Hoechst tile ids differ slightly from PH ids -> use the same region)
            nm = (nuc_cp > 0) & mP
            bh = bgH.get(int(t), gbH)
            rows.append(dict(image=f'{c}_{s}', condition=c, side=s, tile=int(t), region='interior', area_um2=mP.sum() * PX**2, n_nuclei=len(np.unique(nuc_cp[mP])) - 1,
                             ph_mean=float(PH[mP].mean() - bp), ph_median=float(np.median(PH[mP]) - bp), ph_p90=float(np.percentile(PH[mP], 90) - bp),
                             ho_nuc_mean=float(HO[nm].mean() - bh) if nm.sum() > 500 else np.nan, nuc_area_frac=float(nm.sum() / mP.sum()),
                             cell_mask_frac=float((cell[mP] > 0).mean()), bg_ph=bp, bg_ho=bh))
            if mE.sum() >= 5000:
                rows.append(dict(image=f'{c}_{s}', condition=c, side=s, tile=int(t), region='edge30', area_um2=mE.sum() * PX**2, n_nuclei=len(np.unique(nuc_cp[mE])) - 1,
                                 ph_mean=float(PH[mE].mean() - bp), ph_median=float(np.median(PH[mE]) - bp), ph_p90=float(np.percentile(PH[mE], 90) - bp),
                                 ho_nuc_mean=float(HO[(nuc_cp > 0) & mE].mean() - bh) if ((nuc_cp > 0) & mE).sum() > 500 else np.nan, nuc_area_frac=float(((nuc_cp > 0) & mE).sum() / mE.sum()),
                                 cell_mask_frac=float((cell[mE] > 0).mean()), bg_ph=bp, bg_ho=bh))
        print(c, s, 'sheet', round(sheet.sum() * PX**2 / 1e6, 3), 'mm2, interior', round(interior.sum() * PX**2 / 1e6, 3), 'cell-mask coverage of interior', round((cell[interior] > 0).mean(), 2),
              'nuclei/mm2', round((len(np.unique(nuc_cp[interior])) - 1) / (interior.sum() * PX**2 / 1e6)), flush=True)
D = pd.DataFrame(rows); D.to_csv(os.path.join(out, 'sheet_level_1022.csv'), index=False, float_format='%.5g')
pd.set_option('display.width', 250)
S = D.groupby(['region', 'condition', 'side']).agg(n_tiles=('tile', 'size'), ph_mean=('ph_mean', 'mean'), ph_median=('ph_median', 'mean'), ho_nuc=('ho_nuc_mean', 'mean'), nuc_frac=('nuc_area_frac', 'mean'), mask_frac=('cell_mask_frac', 'mean'), nuclei_per_mm2=('n_nuclei', lambda v: v.sum() / D.loc[v.index, 'area_um2'].sum() * 1e6)).round(3)
print(S.to_string())
res = []
for reg in ['interior', 'edge30']:
    g = D[D.region == reg]; ref = g[g.condition == 'Cont']
    for c in ['THz', 'Jasp']:
        x = g[g.condition == c]
        for m in ['ph_mean', 'ph_median', 'ph_p90', 'ho_nuc_mean']:
            a, b = x[m].dropna(), ref[m].dropna()
            res.append(dict(region=reg, comparison=f'{c} vs Cont', metric=m, n_tiles_Cont=len(b), n_tiles_cond=len(a), mean_Cont=b.mean(), mean_cond=a.mean(), ratio=a.mean() / b.mean(), p_mannwhitney_tiles=stats.mannwhitneyu(a, b).pvalue,
                            ratio_Up=x[x.side == 'Up'][m].mean() / ref[ref.side == 'Up'][m].mean(), ratio_Down=x[x.side == 'Down'][m].mean() / ref[ref.side == 'Down'][m].mean()))
R = pd.DataFrame(res); R.to_csv(os.path.join(out, 'sheet_level_1022_tests.csv'), index=False, float_format='%.4g'); print(R.round(3).to_string())
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (m, lab) in zip(axes, [('ph_mean', 'phalloidin 平均 (シート内部, >30 µm; 背景差引き)'), ('ph_mean_edge', 'phalloidin 平均 (縁 0–30 µm 帯)'), ('ho_nuc_mean', 'Hoechst 核内平均 (Cellpose 核マスク)')]):
    reg = 'edge30' if m.endswith('_edge') else 'interior'; mm = 'ph_mean' if m.endswith('_edge') else m
    g = D[D.region == reg]
    for j, c in enumerate(['Cont', 'THz', 'Jasp']):
        v = g[g.condition == c]
        for s, mk in [('Up', '^'), ('Down', 'v')]:
            vv = v[v.side == s][mm].dropna().values; ax.scatter(j + np.random.default_rng(j).uniform(-0.25, 0.25, len(vv)), vv, marker=mk, s=40, color=COL[c], alpha=0.8, edgecolors='white', linewidths=0.6, zorder=3)
        ax.scatter([j], [v[mm].mean()], marker='_', s=600, color='#c0392b', lw=2, zorder=5)
    ref = g[g.condition == 'Cont'][mm].dropna()
    ax.text(0.98, 0.98, '\n'.join(f'{c}: ×{g[g.condition == c][mm].mean() / ref.mean():.2f}, p={stats.mannwhitneyu(g[g.condition == c][mm].dropna(), ref).pvalue:.2g}' for c in ['THz', 'Jasp']), transform=ax.transAxes, ha='right', va='top', fontsize=8.5, color='#52514e')
    ax.set_xticks(range(3)); ax.set_xticklabels(['Cont', 'THz', 'Jasp 10 nM']); ax.set_ylim(0, None); ax.set_title(lab, fontsize=9.5, loc='left'); ax.grid(axis='x', visible=False); ax.set_ylabel('生カウント (1 点 = 1 タイル)')
fig.suptitle('Fig. 18d  20261022: 細胞マスクを使わないシート単位の phalloidin 強度 (タイル = 1 点, △ Up ▽ Down, 赤 = 平均, p = Mann–Whitney vs Cont)', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(out, 'fig18d_sheet_level.png'), dpi=130)
