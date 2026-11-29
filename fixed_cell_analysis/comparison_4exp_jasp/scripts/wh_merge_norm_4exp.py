"""
Merge the two experiments on a common scale: each cell's F-actin mean intensity (raw-tile, background-subtracted) is divided by the
MEAN of the control (THz OFF) cells of the same experiment (all non-border cells, edge + follower). Same for the integrated amount.
Outputs: cells_merged_norm.csv (one row per cell), merged_norm_tests.csv, fig13_actin_mean_normalised.png
Usage: python wh_merge_norm.py <out_dir>
"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LABEL = {'woTHz': 'THz なし', 'withTHz': 'THz あり'}; MARK = {'20260910': 'o', '20260914': 's', '20260919': '^', '20261022': 'D'}
SRC = {'20260910': 'wh/raw_tiles_stacks/polarity_analysis_cellpose', '20260914': 'wh2/stacks_tiles/polarity_analysis_cellpose', '20260919': 'wh3/stacks_tiles/polarity_analysis_cellpose', '20261022': 'wh6f/stacks_tiles/polarity_analysis_cellpose'}
Q = np.arange(5, 96, 5); RNG = np.random.default_rng(0)

def cliffs(x, y):
    x, y = np.asarray(x), np.asarray(y); return float(np.sign(x[:, None] - y[None, :]).mean())

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
parts = []; consts = []
for exp, d in SRC.items():
    c = pd.read_csv(f'{d}/cell_measurements.csv'); c = c[~c.touches_border].copy(); c['experiment'] = exp; c['group'] = np.where(c.leading_edge, 'edge', 'follower')
    ref = c[c.condition == 'woTHz']
    k_mean, k_total = ref.actin_mean.mean(), ref.actin_total.mean()
    c['actin_mean_norm'] = c.actin_mean / k_mean; c['actin_total_norm'] = c.actin_total / k_total
    consts.append(dict(experiment=exp, n_control_cells=len(ref), control_mean_actin_mean=k_mean, control_mean_actin_total=k_total,
                       control_median_actin_mean=ref.actin_mean.median(), control_sd_actin_mean=ref.actin_mean.std()))
    parts.append(c)
M = pd.concat(parts, ignore_index=True)
cols = ['experiment', 'image', 'condition', 'side', 'group', 'label', 'area_um2', 'actin_mean', 'actin_total', 'actin_mean_norm', 'actin_total_norm', 'actin_front', 'actin_rear', 'actin_front_rear_ratio', 'polarity_angle_deg', 'offset_along_norm', 'dist_to_wound_um', 'nuc_hoechst_mean', 'n_tiles', 'tile_main']
M[cols].to_csv(os.path.join(out, 'cells_merged_norm.csv'), index=False, float_format='%.6g')
K = pd.DataFrame(consts); K.to_csv(os.path.join(out, 'merged_norm_constants.csv'), index=False, float_format='%.6g'); print(K.round(2).to_string())

rows = []
fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
for r, (grp, glab) in enumerate([('edge', '先端細胞'), ('follower', '後続細胞')]):
    g = M[M.group == grp]
    for cidx, (m, mlab, ylim) in enumerate([('actin_mean_norm', 'F-actin 平均強度 / 細胞 (各実験の THz なし 平均 = 1)', (0, 3.2)), ('actin_total_norm', 'F-actin 積算量 / 細胞 (各実験の THz なし 平均 = 1)', (0, 4.5))]):
        ax = axes[r, cidx]
        for j, cond in enumerate(['woTHz', 'withTHz']):
            gg = g[g.condition == cond]; rng = np.random.default_rng(j)
            for exp in SRC:
                v = gg[gg.experiment == exp][m].values
                ax.scatter(j + rng.uniform(-0.28, 0.28, len(v)), v, s=9, marker=MARK[exp], color=COL[cond], alpha=0.5, linewidths=0, zorder=3)
            v = gg[m].values
            ax.boxplot(v, positions=[j], widths=0.7, showfliers=False, whis=(5, 95), zorder=4, medianprops=dict(color='#0b0b0b', lw=1.8), boxprops=dict(color='#0b0b0b', lw=1.0), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
            ax.scatter([j], [v.mean()], marker='_', s=500, color='#c0392b', lw=2, zorder=5)
            ax.text(j, ylim[0] + 0.02, f'n={len(v)}', ha='center', va='bottom', fontsize=8, color='#52514e')
        x = g[g.condition == 'withTHz'][m]; y = g[g.condition == 'woTHz'][m]
        p = stats.mannwhitneyu(x, y).pvalue; dl = cliffs(x, y); tt = stats.ttest_ind(x, y, equal_var=False).pvalue
        per = {}
        for exp in SRC:
            xe = g[(g.condition == 'withTHz') & (g.experiment == exp)][m]; ye = g[(g.condition == 'woTHz') & (g.experiment == exp)][m]
            per[exp] = dict(mean_ratio=xe.mean() / ye.mean(), p=stats.mannwhitneyu(xe, ye).pvalue)
        rows.append(dict(group=grp, metric=m, n_woTHz=len(y), n_withTHz=len(x), mean_woTHz=y.mean(), mean_withTHz=x.mean(), mean_ratio=x.mean() / y.mean(),
                         median_woTHz=y.median(), median_withTHz=x.median(), cliffs_delta=dl, p_mannwhitney_pooled=p, p_welch_t_pooled=tt,
                         **{f'mean_ratio_{e}': v['mean_ratio'] for e, v in per.items()}, **{f'p_{e}': v['p'] for e, v in per.items()}))
        ax.axhline(1, color='#0b0b0b', lw=0.7, ls='--'); ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL['woTHz'], LABEL['withTHz']]); ax.set_xlim(-0.7, 1.7); ax.set_ylim(*ylim); ax.grid(axis='x', visible=False)
        ax.set_title(f'{glab}: {mlab}', fontsize=9.5, loc='left')
        ax.text(0.98, 0.98, f'平均 {y.mean():.2f} vs {x.mean():.2f} (×{x.mean()/y.mean():.2f})\n中央値 {y.median():.2f} vs {x.median():.2f}\nMW p={p:.2g}, Welch t p={tt:.2g}, δ={dl:+.2f}\n' + '\n'.join(f'{e}: ×{v["mean_ratio"]:.2f}, p={v["p"]:.2g}' for e, v in per.items()),
                transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
    # merged quantile-matched increase vs level (mean intensity)
    ax = axes[r, 2]
    x = g[g.condition == 'woTHz'].actin_mean_norm.values; y = g[g.condition == 'withTHz'].actin_mean_norm.values
    ox, oy = np.percentile(x, Q), np.percentile(y, Q)
    bx = np.array([np.percentile(RNG.choice(x, len(x)), Q) for _ in range(2000)]); by = np.array([np.percentile(RNG.choice(y, len(y)), Q) for _ in range(2000)])
    lo, hi = np.percentile(by / bx, [2.5, 97.5], axis=0)
    slope = np.polyfit(np.log(ox), np.log(oy), 1)[0]; bs = np.array([np.polyfit(np.log(a), np.log(b), 1)[0] for a, b in zip(bx, by)]); sci = np.percentile(bs, [2.5, 97.5])
    ax.plot(ox, oy / ox, '-o', color='#2a9d8f', ms=4, lw=1.5, label=f'{len(SRC)} 実験マージ, log-QQ 傾き {slope:.2f} [{sci[0]:.2f}, {sci[1]:.2f}]')
    ax.fill_between(ox, lo, hi, color='#2a9d8f', alpha=0.15, lw=0)
    for exp, ls in zip(SRC, ['--', ':', '-.', (0, (4, 1, 1, 1, 1, 1))]):
        xe = g[(g.condition == 'woTHz') & (g.experiment == exp)].actin_mean_norm.values; ye = g[(g.condition == 'withTHz') & (g.experiment == exp)].actin_mean_norm.values
        ax.plot(np.percentile(xe, Q), np.percentile(ye, Q) / np.percentile(xe, Q), ls=ls, color='#52514e', lw=1, label=f'{exp} のみ')
    ax.axhline(1, color='#0b0b0b', lw=0.8); ax.set_xscale('log'); ax.set_xticks([0.4, 0.6, 1, 1.5, 2]); ax.set_xticklabels(['0.4', '0.6', '1', '1.5', '2']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel('元の量 = THz なし の分位点 (規格化平均強度, 対数)'); ax.set_ylabel('増加率 = ON 分位点 / OFF 分位点')
    ax.set_title(f'{glab}: 元の量に対する増加率 (分位点対応, 規格化後マージ)', fontsize=9.5, loc='left'); ax.legend(fontsize=8, frameon=False)
    rows.append(dict(group=grp, metric='actin_mean_norm_logQQ_slope', n_woTHz=len(x), n_withTHz=len(y), mean_ratio=slope, p_mannwhitney_pooled=np.nan, **{'mean_woTHz': sci[0], 'mean_withTHz': sci[1]}))
handles = [Line2D([], [], marker=MARK[e], ls='', color='#52514e', label=e) for e in SRC] + [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in ['woTHz', 'withTHz']] + [Line2D([], [], marker='_', ls='', color='#c0392b', ms=14, mew=2, label='平均')]
fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
fig.suptitle('F-actin 強度: 各実験を THz なし 細胞の平均で規格化して 4 実験をマージ (生タイル、背景差引き)。箱 = 四分位/中央値, ひげ = 5–95%, 赤線 = 平均', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(os.path.join(out, 'fig13_actin_mean_normalised.png'), dpi=130)
T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'merged_norm_tests.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(T.round(3).to_string())
