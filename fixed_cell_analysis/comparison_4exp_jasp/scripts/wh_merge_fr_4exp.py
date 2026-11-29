"""
F-actin front/rear intensity ratio, both experiments merged. The ratio (mean background-subtracted phalloidin signal in the half of the
cell facing the wound / the half facing away, split by the row through the nucleus centroid) is dimensionless, so no normalisation is
needed. Statistics on log2(ratio): Welch t and Mann-Whitney between conditions; one-sample Wilcoxon vs 0 (= front > rear?) per condition.
Usage: python wh_merge_fr.py <out_dir>   (reads cells_merged_norm.csv in out_dir)
"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LABEL = {'woTHz': 'THz なし', 'withTHz': 'THz あり'}; MARK = {'20260910': 'o', '20260914': 's', '20260919': '^', '20261022': 'D'}
out = sys.argv[1]
M = pd.read_csv(os.path.join(out, 'cells_merged_norm.csv'), dtype={'experiment': str})
M = M[np.isfinite(M.actin_front_rear_ratio) & (M.actin_front_rear_ratio > 0)].copy()
M['log2_fr'] = np.log2(M.actin_front_rear_ratio)
EXPS = sorted(M.experiment.unique())

def cliffs(x, y):
    x, y = np.asarray(x), np.asarray(y); return float(np.sign(x[:, None] - y[None, :]).mean())

def box(ax, v, pos, cond, exp_of=None, rng=None):
    if exp_of is None:
        ax.scatter(pos + rng.uniform(-0.28, 0.28, len(v)), v, s=9, color=COL[cond], alpha=0.5, linewidths=0, zorder=3)
    else:
        for exp in EXPS:
            vv = v[exp_of == exp]; ax.scatter(pos + rng.uniform(-0.28, 0.28, len(vv)), vv, s=9, marker=MARK[exp], color=COL[cond], alpha=0.5, linewidths=0, zorder=3)
    ax.boxplot(v, positions=[pos], widths=0.6, showfliers=False, whis=(5, 95), zorder=4, medianprops=dict(color='#0b0b0b', lw=1.8), boxprops=dict(color='#0b0b0b', lw=1.0), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
    ax.scatter([pos], [np.exp2(np.mean(np.log2(v)))], marker='_', s=420, color='#c0392b', lw=2, zorder=5)   # geometric mean

rows = []
fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
for r, (grp, glab) in enumerate([('edge', '先端細胞'), ('follower', '後続細胞')]):
    g = M[M.group == grp]
    # (1) merged
    ax = axes[r, 0]
    for j, cond in enumerate(['woTHz', 'withTHz']):
        gg = g[g.condition == cond]; box(ax, gg.actin_front_rear_ratio.values, j, cond, gg.experiment.values, np.random.default_rng(j))
        w = stats.wilcoxon(gg.log2_fr).pvalue if len(gg) > 5 else np.nan
        ax.text(j, 0.52, f'n={len(gg)}\n幾何平均 {np.exp2(gg.log2_fr.mean()):.3f}\n中央値 {gg.actin_front_rear_ratio.median():.3f}\nvs 1: p={w:.2g}', ha='center', va='bottom', fontsize=7.5, color='#52514e')
    x = g[g.condition == 'withTHz']; y = g[g.condition == 'woTHz']
    p_mw = stats.mannwhitneyu(x.actin_front_rear_ratio, y.actin_front_rear_ratio).pvalue; p_t = stats.ttest_ind(x.log2_fr, y.log2_fr, equal_var=False).pvalue; dl = cliffs(x.actin_front_rear_ratio, y.actin_front_rear_ratio)
    per = {}
    for exp in EXPS:
        xe = x[x.experiment == exp]; ye = y[y.experiment == exp]
        per[exp] = dict(n_OFF=len(ye), n_ON=len(xe), gmean_OFF=np.exp2(ye.log2_fr.mean()), gmean_ON=np.exp2(xe.log2_fr.mean()), median_OFF=ye.actin_front_rear_ratio.median(), median_ON=xe.actin_front_rear_ratio.median(),
                        p_mw=stats.mannwhitneyu(xe.actin_front_rear_ratio, ye.actin_front_rear_ratio).pvalue, p_welch=stats.ttest_ind(xe.log2_fr, ye.log2_fr, equal_var=False).pvalue,
                        p_vs1_OFF=stats.wilcoxon(ye.log2_fr).pvalue, p_vs1_ON=stats.wilcoxon(xe.log2_fr).pvalue)
    rows.append(dict(group=grp, experiment='merged', n_OFF=len(y), n_ON=len(x), gmean_OFF=np.exp2(y.log2_fr.mean()), gmean_ON=np.exp2(x.log2_fr.mean()), median_OFF=y.actin_front_rear_ratio.median(), median_ON=x.actin_front_rear_ratio.median(),
                     p_mw=p_mw, p_welch=p_t, cliffs_delta=dl, p_vs1_OFF=stats.wilcoxon(y.log2_fr).pvalue, p_vs1_ON=stats.wilcoxon(x.log2_fr).pvalue))
    for exp, v in per.items(): rows.append(dict(group=grp, experiment=exp, **v))
    ax.set_yscale('log'); ax.set_ylim(0.5, 2.2); ax.set_yticks([0.5, 0.7, 1.0, 1.4, 2.0]); ax.set_yticklabels(['0.5', '0.7', '1.0', '1.4', '2.0']); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(1, color='#0b0b0b', lw=0.8, ls='--'); ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL['woTHz'], LABEL['withTHz']]); ax.set_xlim(-0.7, 1.7); ax.grid(axis='x', visible=False)
    ax.set_ylabel('F-actin 前方/後方 強度比 (対数軸)'); ax.set_title(f'{glab}: {len(EXPS)} 実験マージ (マーカー = 実験日)', fontsize=9.5, loc='left')
    ax.text(0.98, 0.98, f'なし vs あり: MW p={p_mw:.2g}, Welch t(log) p={p_t:.2g}, δ={dl:+.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=8, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
    # (2) per experiment
    ax = axes[r, 1]; labels = []
    for j, (exp, cond) in enumerate([(e, c) for e in EXPS for c in ['woTHz', 'withTHz']]):
        gg = g[(g.experiment == exp) & (g.condition == cond)]; box(ax, gg.actin_front_rear_ratio.values, j, cond, None, np.random.default_rng(j)); labels.append(f'{exp}\n{LABEL[cond]}')
        ax.text(j, 0.52, f'n={len(gg)}\n{np.exp2(gg.log2_fr.mean()):.3f}', ha='center', va='bottom', fontsize=7.5, color='#52514e')
    ax.set_yscale('log'); ax.set_ylim(0.5, 2.2); ax.set_yticks([0.5, 0.7, 1.0, 1.4, 2.0]); ax.set_yticklabels(['0.5', '0.7', '1.0', '1.4', '2.0']); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(1, color='#0b0b0b', lw=0.8, ls='--'); ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8); ax.grid(axis='x', visible=False)
    ax.set_title(f'{glab}: 実験日ごと (数字 = 幾何平均)', fontsize=9.5, loc='left')
    ax.text(0.98, 0.98, '\n'.join(f'{e}: {v["gmean_OFF"]:.3f} vs {v["gmean_ON"]:.3f}, MW p={v["p_mw"]:.2g}' for e, v in per.items()), transform=ax.transAxes, ha='right', va='top', fontsize=8, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
    # (3) distributions of log2 ratio (merged)
    ax = axes[r, 2]
    bins = np.linspace(-1.2, 1.2, 41)
    for cond in ['woTHz', 'withTHz']:
        gg = g[g.condition == cond]
        ax.hist(gg.log2_fr, bins=bins, histtype='stepfilled', alpha=0.35, color=COL[cond], density=True, label=f'{LABEL[cond]} (n={len(gg)})')
        ax.axvline(gg.log2_fr.mean(), color=COL[cond], lw=1.5, ls='--')
    ax.axvline(0, color='#0b0b0b', lw=0.8); ax.set_xlabel('log₂(前方/後方)  (+ = 創傷側が明るい)'); ax.set_yticks([]); ax.legend(fontsize=8, frameon=False)
    ax.set_title(f'{glab}: 分布 (点線 = 平均)', fontsize=9.5, loc='left')
handles = [Line2D([], [], marker=MARK[e], ls='', color='#52514e', label=e) for e in EXPS] + [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in ['woTHz', 'withTHz']] + [Line2D([], [], marker='_', ls='', color='#c0392b', ms=14, mew=2, label='幾何平均')]
fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
fig.suptitle('F-actin 前方/後方 強度比: 核重心を通る移動軸に垂直な線で細胞を 2 分し、創傷側の平均 / 反対側の平均\n(生タイル、タイルごと背景差引き; 無次元なので規格化なしで 4 実験をマージ)', x=0.01, ha='left', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(out, 'fig14_actin_front_rear_merged.png'), dpi=130)
T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'merged_fr_tests.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(T.round(4).to_string())
