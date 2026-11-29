"""
Quantile-matched 'increase ratio' vs 'original level'. Cells are not paired between THz ON and OFF, so the per-cell increase is not
observable; instead the q-th percentile of the ON distribution is compared with the q-th percentile of the OFF distribution
(rank-preservation assumption). ratio(q) = ON_q / OFF_q plotted against OFF_q (= the level of a cell at that rank before THz).
A pure scalar factor (staining concentration, exposure) gives a flat ratio and a log-QQ slope of 1.
95 % CI by bootstrap (2000 resamples of cells within each condition). Hoechst nuclear mean is shown as the scalar reference.
Usage: python wh_qq.py <out_dir>
"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
SRC = {'20260910': 'wh/raw_tiles_stacks/polarity_analysis_cellpose', '20260914': 'wh2/stacks_tiles/polarity_analysis_cellpose', '20260919': 'wh3/stacks_tiles/polarity_analysis_cellpose', '20261022': 'wh6f/stacks_tiles/polarity_analysis_cellpose'}
Q = np.arange(5, 96, 5); RNG = np.random.default_rng(0); NB = 2000
METRICS = [('actin_mean', 'F-actin 平均強度 (細胞)', '#2a9d8f'), ('actin_total', 'F-actin 積算量 (細胞)', '#e9a23b'), ('nuc_hoechst_mean', 'Hoechst 核内平均 (参照)', '#8a8a8a')]

def qq(x, y):
    """x = OFF cells, y = ON cells -> per-quantile ratio with bootstrap CI, and log-QQ slope with CI"""
    ox, oy = np.percentile(x, Q), np.percentile(y, Q)
    bx = np.array([np.percentile(RNG.choice(x, len(x)), Q) for _ in range(NB)]); by = np.array([np.percentile(RNG.choice(y, len(y)), Q) for _ in range(NB)])
    br = by / bx
    lo, hi = np.percentile(br, [2.5, 97.5], axis=0)
    slope = np.polyfit(np.log(ox), np.log(oy), 1)[0]
    bs = np.array([np.polyfit(np.log(a), np.log(b), 1)[0] for a, b in zip(bx, by)])
    return ox, oy, oy / ox, lo, hi, slope, np.percentile(bs, [2.5, 97.5])

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
cells = []; qrows = []; srows = []
fig, axes = plt.subplots(2 * len(SRC), 2, figsize=(11, 3.75 * 2 * len(SRC)))
r = 0
for exp, d in SRC.items():
    c = pd.read_csv(f'{d}/cell_measurements.csv'); c = c[~c.touches_border].copy(); c['experiment'] = exp; c['group'] = np.where(c.leading_edge, 'edge', 'follower')
    cells.append(c[['experiment', 'image', 'condition', 'side', 'group', 'label', 'area_um2', 'actin_mean', 'actin_total', 'actin_front_rear_ratio', 'nuc_hoechst_mean', 'nuc_hoechst_integrated', 'nuc_area_um2', 'n_tiles', 'tile_main']])
    for grp, glab in [('edge', '先端細胞'), ('follower', '後続細胞')]:
        g = c[c.group == grp]
        axL, axR = axes[r]
        for m, mlab, col in METRICS:
            x = g[g.condition == 'woTHz'][m].dropna().values; y = g[g.condition == 'withTHz'][m].dropna().values
            ox, oy, ratio, lo, hi, slope, sci = qq(x, y)
            for q, a, b, rr, l, h in zip(Q, ox, oy, ratio, lo, hi):
                qrows.append(dict(experiment=exp, group=grp, metric=m, percentile=q, OFF_value=a, ON_value=b, ratio=rr, ratio_ci_lo=l, ratio_ci_hi=h))
            srows.append(dict(experiment=exp, group=grp, metric=m, n_OFF=len(x), n_ON=len(y), median_ratio=np.median(y) / np.median(x), logQQ_slope=slope, slope_ci_lo=sci[0], slope_ci_hi=sci[1],
                              ratio_p10=ratio[Q == 10][0], ratio_p50=ratio[Q == 50][0], ratio_p90=ratio[Q == 90][0]))
            # left: ratio vs original level, x normalised to the OFF median so the three metrics share an axis
            xn = ox / np.median(x)
            axL.plot(xn, ratio, '-o', color=col, ms=4, lw=1.5, label=f'{mlab}  (log-QQ 傾き {slope:.2f} [{sci[0]:.2f}, {sci[1]:.2f}])')
            axL.fill_between(xn, lo, hi, color=col, alpha=0.15, lw=0)
            if m == 'actin_mean':
                axR.plot(ox, oy, 'o', color=col, ms=4, label='分位点 (5–95%, 5% 刻み)')
                lim = [min(ox.min(), oy.min()) * 0.9, max(ox.max(), oy.max()) * 1.1]
                axR.plot(lim, lim, '-', color='#0b0b0b', lw=0.8, label='ON = OFF')
                k = np.median(y) / np.median(x); axR.plot(lim, [v * k for v in lim], '--', color='#52514e', lw=0.8, label=f'スカラー ×{k:.2f} (中央値比)')
                axR.set_xscale('log'); axR.set_yscale('log'); axR.set_xlim(lim); axR.set_ylim(lim)
                axR.set_xlabel('THz なし の分位点 (F-actin 平均強度, 生カウント)'); axR.set_ylabel('THz あり の同じ分位点')
                axR.set_title(f'{exp} {glab}: 分位点–分位点プロット (n = {len(x)} vs {len(y)})', fontsize=9.5, loc='left'); axR.legend(fontsize=8, frameon=False, loc='upper left')
        axL.axhline(1, color='#0b0b0b', lw=0.8); axL.set_xscale('log')
        axL.set_xlabel('元の量 = THz なし の分位点値 / THz なし 中央値 (対数)'); axL.set_ylabel('増加率 = ON 分位点 / OFF 分位点')
        axL.set_title(f'{exp} {glab}: 元の量に対する増加率 (分位点対応, 帯 = ブートストラップ 95% CI)', fontsize=9.5, loc='left'); axL.legend(fontsize=7.5, frameon=False, loc='upper right')
        r += 1
fig.suptitle('F-actin の増加率と元の量の関係 (細胞は ON/OFF で対応しないため、同じ順位の分位点どうしを比較。スカラー因子なら水平 / 傾き 1)', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(out, 'fig12_actin_increase_vs_level.png'), dpi=130)
pd.concat(cells).to_csv(os.path.join(out, 'qq_cells.csv'), index=False, float_format='%.6g')
pd.DataFrame(qrows).to_csv(os.path.join(out, 'qq_quantiles.csv'), index=False, float_format='%.5g')
S = pd.DataFrame(srows); S.to_csv(os.path.join(out, 'qq_summary.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(S.round(3).to_string())
