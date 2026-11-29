"""fig17b: the fig8 alignment of edge cells split into margin (<= 3 um from the wound) and interior. Usage: python wh_edge_order_plot.py <out_dir>"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LABEL = {'woTHz': 'THz なし', 'withTHz': 'THz あり'}
SRC = {'20260910': 'wh4/edge20_0910', '20260914': 'wh4/edge20_0914', '20260919': 'wh4/edge20_0919', '20261022': 'wh4/edge20_1022f'}
out = sys.argv[1]
C = pd.concat([pd.read_csv(os.path.join(d, 'edge_order_cells.csv')).assign(experiment=e) for e, d in SRC.items()], ignore_index=True)
C.to_csv(os.path.join(out, 'edge_order_cells_merged.csv'), index=False, float_format='%.5g')
M = [('align_all', '配向 (fig8 と同じ): 細胞全体\ncos 2θ, −1 = 創傷縁に平行', (-1, 1)), ('align_margin', '配向: 縁 0–3 µm のみ', (-1, 1)), ('align_inner', '配向: 内部 (> 3 µm) のみ', (-1, 1)),
     ('cos2d_deep', '局所の縁に対する向き ⟨cos 2Δ⟩: 10 µm 以深', (-1, 1)), ('frac_w_margin', '骨格 (リッジ強度重み) のうち\n縁 0–3 µm にある割合', (0, 0.8))]
fig, axes = plt.subplots(1, 5, figsize=(24, 5)); rows = []
for ax, (m, lab, yl) in zip(axes, M):
    xs = []; xt = []
    for i, e in enumerate(SRC):
        for j, cond in enumerate(['woTHz', 'withTHz']):
            v = C[(C.experiment == e) & (C.condition == cond)][m].dropna().values; x0 = i * 2.6 + j; xs.append(x0); xt.append(f'{e[-4:]}\n{LABEL[cond]}')
            rng = np.random.default_rng(i * 2 + j)
            ax.scatter(x0 + rng.uniform(-0.28, 0.28, len(v)), v, s=9, color=COL[cond], alpha=0.5, linewidths=0, zorder=3)
            if len(v):
                ax.boxplot(v, positions=[x0], widths=0.65, showfliers=False, whis=(5, 95), zorder=4, medianprops=dict(color='#0b0b0b', lw=1.8), boxprops=dict(color='#0b0b0b', lw=1.0), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
                ax.scatter([x0], [np.mean(v)], marker='_', s=380, color='#c0392b', lw=2, zorder=5)
        x = C[(C.experiment == e) & (C.condition == 'withTHz')][m].dropna(); y = C[(C.experiment == e) & (C.condition == 'woTHz')][m].dropna()
        p = stats.mannwhitneyu(x, y).pvalue
        ax.text(i * 2.6 + 0.5, yl[1] - (yl[1] - yl[0]) * 0.03, f'{y.median():.2f} → {x.median():.2f}\np={p:.2g}', ha='center', va='top', fontsize=8, color='#52514e')
        rows.append(dict(metric=m, experiment=e, n_woTHz=len(y), n_withTHz=len(x), median_woTHz=y.median(), median_withTHz=x.median(), mean_woTHz=y.mean(), mean_withTHz=x.mean(), p_mannwhitney=p))
    ax.set_xticks(xs); ax.set_xticklabels(xt, fontsize=8); ax.set_ylim(*yl); ax.set_title(lab, fontsize=9.5, loc='left'); ax.grid(axis='x', visible=False)
    if m.startswith('align') or m.startswith('cos2d'): ax.axhline(0, color='#0b0b0b', lw=0.6, ls='--')
handles = [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in ['woTHz', 'withTHz']] + [Line2D([], [], marker='_', ls='', color='#c0392b', ms=14, mew=2, label='平均')]
fig.legend(handles=handles, loc='upper right', ncol=3, frameon=False, fontsize=9.5)
fig.suptitle('先端細胞の線維配向 (fig8 の指標) を 縁 0–3 µm と内部に分けたもの (20x, 細胞 1 個 = 1 点; 線維骨格 = branch_analysis と同じ)', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(out, 'fig17b_edge_alignment_split.png'), dpi=130)
pd.DataFrame(rows).to_csv(os.path.join(out, 'edge_order_tests.csv'), index=False, float_format='%.4g')
