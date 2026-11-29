"""Fibre-skeleton junction (branch/crossing) metrics: 20x per cell (3 experiments merged) and 60x per 50-um edge bin (2 experiments).
Usage: python wh_branch_plot.py <out_dir>"""
import os, sys, numpy as np, pandas as pd, tifffile
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LABEL = {'woTHz': 'THz なし', 'withTHz': 'THz あり'}; MARK = {'20260910': 'o', '20260914': 's', '20260919': '^', '20261022': 'D'}
SRC20 = {'20260910': 'wh/raw_stacks/branch_analysis', '20260914': 'wh2/stacks/branch_analysis', '20260919': 'wh3/stacks/branch_analysis', '20261022': 'wh6f/stacks/branch_analysis'}
SRC60 = {'20260914': 'wh2/x60_raw/branch_analysis', '20260919': 'wh3/x60_raw/branch_analysis', '20261022': 'wh6f/x60_raw/branch_analysis'}
out = sys.argv[1]; os.makedirs(out, exist_ok=True)

def cliffs(x, y):
    x, y = np.asarray(x), np.asarray(y); return float(np.sign(x[:, None] - y[None, :]).mean())

def box(ax, v, pos, cond, marks, rng):
    for mk, sel in marks: ax.scatter(pos + rng.uniform(-0.28, 0.28, sel.sum()), v[sel], s=9, marker=mk, color=COL[cond], alpha=0.5, linewidths=0, zorder=3)
    if len(v):
        ax.boxplot(v, positions=[pos], widths=0.65, showfliers=False, whis=(5, 95), zorder=4, medianprops=dict(color='#0b0b0b', lw=1.8), boxprops=dict(color='#0b0b0b', lw=1.0), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
        ax.scatter([pos], [np.mean(v)], marker='_', s=380, color='#c0392b', lw=2, zorder=5)

def panel(ax, df, m, title, ylim, groups, key, rows, tag, exps):
    xs = [0, 1, 2.6, 3.6][:len(groups)]
    for x0, (grp, cond) in zip(xs, groups):
        g = df[(df[key] == grp) & (df.condition == cond)]; v = g[m].dropna(); gg = g.loc[v.index]
        box(ax, v.values, x0, cond, [(MARK[e], (gg.experiment == e).values) for e in exps], np.random.default_rng(int(x0 * 10)))
        ax.text(x0, ylim[0] + (ylim[1] - ylim[0]) * 0.01, f'n={len(v)}', ha='center', va='bottom', fontsize=8, color='#52514e')
    txt = []
    for grp in dict.fromkeys(g0 for g0, _ in groups):
        g = df[df[key] == grp]; x = g[g.condition == 'withTHz'][m].dropna(); y = g[g.condition == 'woTHz'][m].dropna()
        if len(x) < 3 or len(y) < 3: continue
        p = stats.mannwhitneyu(x, y).pvalue; d = cliffs(x, y)
        per = {e: (stats.mannwhitneyu(x[g.loc[x.index, 'experiment'] == e], y[g.loc[y.index, 'experiment'] == e]).pvalue if (g.loc[x.index, 'experiment'] == e).sum() > 2 and (g.loc[y.index, 'experiment'] == e).sum() > 2 else np.nan) for e in exps}
        txt.append(f'{grp}: {y.median():.3g} vs {x.median():.3g}, p={p:.2g}, δ={d:+.2f} [' + ', '.join(f'{e[-4:]} p={v:.2g}' for e, v in per.items()) + ']')
        rows.append(dict(figure=tag, metric=m, group=grp, n_woTHz=len(y), n_withTHz=len(x), median_woTHz=y.median(), median_withTHz=x.median(), mean_woTHz=y.mean(), mean_withTHz=x.mean(), cliffs_delta=d, p_mannwhitney=p, **{f'p_{e}': v for e, v in per.items()}))
    ax.set_xticks(xs); ax.set_xticklabels([f'{g}\n{LABEL[c]}' for g, c in groups], fontsize=8.5); ax.set_xlim(-0.7, xs[-1] + 0.7); ax.set_ylim(*ylim); ax.grid(axis='x', visible=False)
    ax.set_title(title, fontsize=9.5, loc='left')
    ax.text(0.98, 0.98, '\n'.join(txt), transform=ax.transAxes, ha='right', va='top', fontsize=7, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)

rows = []
# ---------- 20x per cell
parts = []
for e, d in SRC20.items():
    c = pd.read_csv(os.path.join(d, 'branch_cells.csv')); c = c[~c.touches_border].copy(); c['experiment'] = e; c['group'] = np.where(c.leading_edge, '先端', '後続')
    ref = c[c.condition == 'woTHz']
    for m in ['junctions_per_100um2', 'n_junctions']: c[m + '_norm'] = c[m] / ref[m].mean()
    parts.append(c)
C = pd.concat(parts, ignore_index=True); C.to_csv(os.path.join(out, 'branch_cells_merged.csv'), index=False, float_format='%.5g')
M20 = [('junctions_per_100um', '分岐・交差点数 / 骨格長 100 µm', (0, 40)), ('junctions_per_100um2', '分岐・交差点数 / 細胞質 100 µm²', (0, 12)),
       ('n_junctions', '分岐・交差点数 / 細胞', (0, 300)), ('Y_fraction', 'Y 型 (3 本) の割合', (0.4, 1.0)), ('segment_len_mean_um', '分岐間の骨格長 平均 (µm)', (1, 4)),
       ('skeleton_um', '骨格長 / 細胞 (µm)', (0, 1200))]
groups = [('先端', 'woTHz'), ('先端', 'withTHz'), ('後続', 'woTHz'), ('後続', 'withTHz')]
fig, axes = plt.subplots(2, 3, figsize=(16, 8.2))
for ax, (m, lab, yl) in zip(axes.ravel(), M20): panel(ax, C, m, lab, yl, groups, 'group', rows, '20x cells', list(SRC20))
handles = [Line2D([], [], marker=MARK[e], ls='', color='#52514e', label=e) for e in SRC20] + [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in ['woTHz', 'withTHz']] + [Line2D([], [], marker='_', ls='', color='#c0392b', ms=14, mew=2, label='平均')]
fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
fig.suptitle('F-actin 線維骨格の分岐・交差点 (20x, 細胞 1 個 = 1 点, 4 実験マージ)。分岐点 = 骨格で 3 本以上が集まる点; Y = 3 本 (分岐/合流), X = 4 本以上 (交差)', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(os.path.join(out, 'fig16_branches_20x.png'), dpi=130); plt.close(fig)
# ---------- 60x per bin
parts = []
for e, d in SRC60.items():
    b = pd.read_csv(os.path.join(d, 'branch_bins60.csv')); b['experiment'] = e; parts.append(b)
B = pd.concat(parts, ignore_index=True); B.to_csv(os.path.join(out, 'branch_bins60_merged.csv'), index=False, float_format='%.5g')
M60 = [('junctions_per_100um2', '分岐・交差点数 / シート 100 µm²', (0, 26)), ('junctions_per_100um', '分岐・交差点数 / 骨格長 100 µm', (10, 56)),
       ('skeleton_per_area', '骨格長 / 面積 (µm/µm²)', (0.2, 0.7)), ('Y_fraction', 'Y 型の割合', (0.8, 1.05))]
groups60 = [('0-20um', 'woTHz'), ('0-20um', 'withTHz'), ('20-60um', 'woTHz'), ('20-60um', 'withTHz')]
fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
for ax, (m, lab, yl) in zip(axes.ravel(), M60): panel(ax, B, m, lab, yl, groups60, 'band', rows, '60x bins', list(SRC60))
handles = [Line2D([], [], marker=MARK[e], ls='', color='#52514e', label=e) for e in SRC60] + [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in ['woTHz', 'withTHz']]
fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
fig.suptitle('F-actin 線維骨格の分岐・交差点 (60x, ゲイン補正なし生タイル, 自由端から 0–20 µm / 20–60 µm のシート, 50 µm 区間 = 1 点; 0914 + 0919 + 1022)', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(out, 'fig16b_branches_60x.png'), dpi=130); plt.close(fig)
# per-image 60x summary
img = B.groupby(['experiment', 'image', 'condition', 'band']).agg(area=('sheet_area_um2', 'sum'), skel=('skeleton_um', 'sum'), nj=('n_junctions', 'sum'), nY=('n_Y', 'sum')).reset_index()
img['junctions_per_100um2'] = img.nj / img.area * 100; img['junctions_per_100um'] = img.nj / img.skel * 100; img['Y_fraction'] = img.nY / img.nj
img.to_csv(os.path.join(out, 'branch_images60.csv'), index=False, float_format='%.5g')
T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'branch_tests.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(T.round(3).to_string()); print(img.round(3).to_string())
