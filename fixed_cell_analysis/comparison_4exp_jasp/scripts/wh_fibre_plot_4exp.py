"""
Fig. 8 (F-actin fine-structure metrics per cell, from wh_fibers.py) - per experiment and with the two experiments merged.
Groups: leading-edge cells (touching the wound) vs followers, THz OFF vs ON; image-border cells excluded.
Merged figure: raw values pooled (marker = experiment). Detection-dependent metrics (fibre density, puncta density, protrusions)
are additionally shown normalised to the mean of the control (THz OFF) cells of each experiment, because the ridge/blob detection
sensitivity depends on the signal-to-noise of each experiment's images.
Usage: python wh_fibre_plot.py <out_dir> 20260910=<fibre dir> 20260914=<fibre dir>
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
METRICS = [('fibre_length_per_area', '線維骨格長 / 細胞面積 (µm/µm²)', (0, 0.5), None),
           ('fibre_order', '線維の配向秩序パラメータ (0 = 等方, 1 = 全て平行)', (0, 1), None),
           ('fibre_align_migration', '線維の移動軸への配向 <cos2θ> (+1 平行, −1 創傷縁に平行)', (-1, 1), 0.0),
           ('coherency_mean', '構造テンソルの coherency (細胞質平均)', (0.2, 0.8), None),
           ('puncta_per_100um2', 'アクチン点状構造 密度 (個 / 100 µm²)', (0, 5), None),
           ('protrusions_per_100um', '自由端の突起 (個 / 100 µm; 先端細胞のみ, 20x)', (0, 8), None)]
NORM = ['fibre_length_per_area', 'puncta_per_100um2', 'protrusions_per_100um']

def cliffs(x, y):
    x, y = np.asarray(x), np.asarray(y); return float(np.sign(x[:, None] - y[None, :]).mean())

def load(exps):
    parts = []
    for name, d in exps.items():
        fb = pd.read_csv(os.path.join(d, 'fibre_measurements.csv')); fb = fb[~fb.touches_border].copy(); fb['experiment'] = name
        fb['group'] = np.where(fb.leading_edge, 'edge', 'follower')
        ref = fb[fb.condition == 'woTHz']
        for m in NORM: fb[m + '_norm'] = fb[m] / ref[m].mean()
        parts.append(fb)
    return pd.concat(parts, ignore_index=True)

def panel(ax, df, m, title, ylim, ref, exps, rows, tag):
    groups = [('edge', 'woTHz'), ('edge', 'withTHz'), ('follower', 'woTHz'), ('follower', 'withTHz')]
    if m.startswith('protrusions'): groups = groups[:2]
    xs = [0, 1, 2.6, 3.6][:len(groups)]
    for x0, (grp, cond) in zip(xs, groups):
        g = df[(df.group == grp) & (df.condition == cond)]; rng = np.random.default_rng(int(x0 * 10))
        for e in exps:
            v = g[g.experiment == e][m].dropna().values
            ax.scatter(x0 + rng.uniform(-0.28, 0.28, len(v)), v, s=9, marker=MARK[e], color=COL[cond], alpha=0.5, linewidths=0, zorder=3)
        v = g[m].dropna().values
        if len(v):
            ax.boxplot(v, positions=[x0], widths=0.7, showfliers=False, whis=(5, 95), zorder=4, medianprops=dict(color='#0b0b0b', lw=1.8), boxprops=dict(color='#0b0b0b', lw=1.0), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
            ax.scatter([x0], [v.mean()], marker='_', s=380, color='#c0392b', lw=2, zorder=5)
        ax.text(x0, ylim[0] + (ylim[1] - ylim[0]) * 0.01, f'n={len(v)}', ha='center', va='bottom', fontsize=8, color='#52514e')
    txt = []
    for grp, glab in [('edge', '先端'), ('follower', '後続')]:
        if m.startswith('protrusions') and grp == 'follower': continue
        g = df[df.group == grp]; x = g[g.condition == 'withTHz'][m].dropna(); y = g[g.condition == 'woTHz'][m].dropna()
        if len(x) < 3 or len(y) < 3: continue
        p = stats.mannwhitneyu(x, y).pvalue; d = cliffs(x, y)
        per = {}
        for e in exps:
            xe = x[g.loc[x.index, 'experiment'] == e] if len(exps) > 1 else x; ye = y[g.loc[y.index, 'experiment'] == e] if len(exps) > 1 else y
            per[e] = stats.mannwhitneyu(xe, ye).pvalue if len(xe) > 2 and len(ye) > 2 else np.nan
        txt.append(f'{glab}: {y.median():.3g} vs {x.median():.3g}, p={p:.2g}, δ={d:+.2f}' + (('  [' + ', '.join(f'{e[-4:]} p={v:.2g}' for e, v in per.items()) + ']') if len(exps) > 1 else ''))
        rows.append(dict(figure=tag, metric=m, group=grp, n_woTHz=len(y), n_withTHz=len(x), median_woTHz=y.median(), median_withTHz=x.median(), mean_woTHz=y.mean(), mean_withTHz=x.mean(), cliffs_delta=d, p_mannwhitney=p, **{f'p_{e}': v for e, v in per.items()}))
    if ref is not None: ax.axhline(ref, color='#0b0b0b', lw=0.7, ls='--')
    ax.set_xticks(xs); ax.set_xticklabels([f'{"先端細胞" if g == "edge" else "後続細胞"}\n{LABEL[c]}' for g, c in groups], fontsize=8.5); ax.set_xlim(-0.7, xs[-1] + 0.7); ax.set_ylim(*ylim); ax.grid(axis='x', visible=False)
    ax.set_title(title, fontsize=9.5, loc='left')
    ax.text(0.98, 0.98, '\n'.join(txt), transform=ax.transAxes, ha='right', va='top', fontsize=7, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)

def figure(df, exps, path, suptitle, tag, rows, normalised=False):
    mets = list(METRICS)
    if normalised: mets += [(m + '_norm', lab.split(' (')[0] + '\n(各実験の THz なし 平均 = 1)', (0, 3.5), 1.0) for m, lab, _, _ in METRICS if m in NORM]
    ncol = 3; nrow = int(np.ceil(len(mets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.3 * ncol, 3.9 * nrow))
    for ax, (m, lab, yl, r) in zip(axes.ravel(), mets): panel(ax, df, m, lab, yl, r, exps, rows, tag)
    for ax in axes.ravel()[len(mets):]: ax.set_axis_off()
    handles = ([Line2D([], [], marker=MARK[e], ls='', color='#52514e', label=e) for e in exps] if len(exps) > 1 else []) + [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in ['woTHz', 'withTHz']] + [Line2D([], [], marker='_', ls='', color='#c0392b', ms=14, mew=2, label='平均')]
    fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle(suptitle, x=0.01, ha='left', fontsize=10.5); fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(path, dpi=130); plt.close(fig)

if __name__ == '__main__':
    out = sys.argv[1]; exps = dict(a.split('=') for a in sys.argv[2:]); os.makedirs(out, exist_ok=True)
    df = load(exps); rows = []
    for e, d in exps.items():
        figure(df[df.experiment == e], [e], os.path.join(d, 'fig8_fibre_metrics.png'), f'{e}: F-actin 微細構造の指標 (Cellpose 細胞, 画像端除外, 核と外周 3 px を除く細胞質; 閾値 = 創傷雑音の中央値 + 5 MAD)', e, rows)
    figure(df, list(exps), os.path.join(out, 'fig8_fibre_metrics_merged.png'),
           'Fig. 8 (4 実験マージ): F-actin 微細構造の指標, 細胞 1 個 = 1 点 (○ 0910, □ 0914, △ 0919, ◇ 1022), 箱 = 四分位/中央値, ひげ = 5–95%, 赤線 = 平均。MW = Mann–Whitney, δ = Cliff\'s delta, [ ] = 実験ごとの p', 'merged', rows, normalised=True)
    df.to_csv(os.path.join(out, 'fibre_cells_merged.csv'), index=False, float_format='%.6g')
    T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'fibre_merged_tests.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(T[T.figure == 'merged'].round(3).to_string())
