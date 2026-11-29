"""
Cell-level comparison (one point per cell), pooling experiments. Intensities are normalised per experiment
(divided by the MEAN of all analysed control (woTHz) cells of that experiment) because exposure differed between days.
Usage: python wh_cellplot.py <out_dir> exp1=<polarity dir>,<fibre dir> exp2=...
"""
import os, sys, glob, numpy as np, pandas as pd
TILE_BG = []
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LABEL = {'woTHz': 'THz なし', 'withTHz': 'THz あり'}
MARK = {0: 'o', 1: 's', 2: '^', 3: 'D'}

def cliffs(x, y):
    x, y = np.asarray(x), np.asarray(y); return float(np.sign(x[:, None] - y[None, :]).mean())

def load(exps):
    parts = []
    for i, (name, dirs) in enumerate(exps.items()):
        c = pd.read_csv(os.path.join(dirs[0], 'cell_measurements.csv'))
        if len(dirs) > 1 and os.path.exists(os.path.join(dirs[1], 'fibre_measurements.csv')):
            fb = pd.read_csv(os.path.join(dirs[1], 'fibre_measurements.csv'))[['image', 'label', 'fibre_order', 'fibre_align_migration', 'coherency_mean', 'fibre_length_per_area', 'puncta_per_100um2']]
            c = c.merge(fb, on=['image', 'label'], how='left')
        c = c[~c.touches_border].copy(); c['experiment'] = name; c['exp_idx'] = i
        if 'n_tiles' not in c: c['n_tiles'] = 1
        tb = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(glob.escape(dirs[0]), '*_tile_backgrounds.csv')))]
        if tb:
            tb = pd.concat(tb); tb['experiment'] = name
            tb = tb.merge(c[['image', 'condition']].drop_duplicates(), on='image', how='left'); TILE_BG.append(tb)
        ref = c[c.condition == 'woTHz']
        c['actin_mean_rel'] = c.actin_mean / ref.actin_mean.mean()
        c['actin_total_rel'] = c.actin_total / ref.actin_total.mean()
        c['abs_polarity_angle'] = c.polarity_angle_deg.abs()
        parts.append(c)
    return pd.concat(parts, ignore_index=True)

METRICS = [('offset_along_norm', '核→細胞重心オフセット\n(移動方向成分 / √面積; + = 創傷側)', (-0.6, 0.8), 0.0),
           ('abs_polarity_angle', '極性角 |θ| (°)\n0 = 創傷方向, 180 = 後方', (0, 180), None),
           ('aspect_ratio', 'アスペクト比 (長軸/短軸)', (1, 4), None),
           ('align_cos2', '長軸の配向 cos2θ\n(+1 移動軸に平行, −1 垂直)', (-1, 1), 0.0),
           ('solidity', 'Solidity', (0.6, 1.0), None),
           ('area_um2', '細胞面積 (µm²)', (0, 6000), None),
           ('actin_mean_rel', 'F-actin 平均強度\n(実験ごとの対照平均 = 1)', (0, 3), 1.0),
           ('actin_total_rel', 'F-actin 積算量 / 細胞\n(実験ごとの対照平均 = 1)', (0, 5), 1.0),
           ('actin_front_rear_ratio', 'F-actin 前方/後方 強度比', (0.5, 1.8), 1.0),
           ('fibre_order', '線維の配向秩序 (0 等方 – 1 平行)', (0, 1), None),
           ('nuc_eccentricity', '核の離心率', (0, 1), None),
           ('dna_content_rel', 'DNA 量の目安 (G1 = 1)', (0, 3), None)]

def panel(ax, df, m, ylabel, ylim, ref):
    stats_rows = []
    for j, cond in enumerate(['woTHz', 'withTHz']):
        g = df[df.condition == cond]
        rng = np.random.default_rng(j)
        for k, ex in enumerate(sorted(df.exp_idx.unique())):
            v = g[g.exp_idx == ex][m].dropna().values
            ax.scatter(j + rng.uniform(-0.28, 0.28, len(v)), v, s=9, marker=MARK[k], color=COL[cond], alpha=0.5, linewidths=0, zorder=3)
        v = g[m].dropna().values
        if len(v):
            ax.boxplot(v, positions=[j], widths=0.7, showfliers=False, whis=(5, 95), zorder=4,
                       medianprops=dict(color='#0b0b0b', lw=1.8), boxprops=dict(color='#0b0b0b', lw=1.0), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
            ax.text(j, ylim[0], f'n={len(v)}', ha='center', va='bottom', fontsize=8, color='#52514e')
    x = df[df.condition == 'withTHz'][m].dropna(); y = df[df.condition == 'woTHz'][m].dropna()
    p = stats.mannwhitneyu(x, y).pvalue if len(x) > 2 and len(y) > 2 else np.nan
    d = cliffs(x, y) if len(x) > 2 and len(y) > 2 else np.nan
    # sensitivity: cells lying on one source tile only (no tile seam inside the cell)
    ns = df[df.n_tiles == 1]; xs = ns[ns.condition == 'withTHz'][m].dropna(); ys = ns[ns.condition == 'woTHz'][m].dropna()
    p_ns = stats.mannwhitneyu(xs, ys).pvalue if len(xs) > 2 and len(ys) > 2 else np.nan
    per_exp = {}
    for ex, ge in df.groupby('experiment'):
        xe = ge[ge.condition == 'withTHz'][m].dropna(); ye = ge[ge.condition == 'woTHz'][m].dropna()
        per_exp[ex] = stats.mannwhitneyu(xe, ye).pvalue if len(xe) > 2 and len(ye) > 2 else np.nan
    if ref is not None: ax.axhline(ref, color='#0b0b0b', lw=0.7, ls='--')
    ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL['woTHz'], LABEL['withTHz']]); ax.set_xlim(-0.7, 1.7); ax.set_ylim(*ylim)
    ax.set_title(ylabel, fontsize=9.5, loc='left'); ax.grid(axis='x', visible=False)
    ax.text(0.98, 0.98, f'中央値 {y.median():.3g} vs {x.median():.3g}\nMW p={p:.3g}, δ={d:+.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=8, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
    return dict(metric=ylabel.replace('\n', ' '), n_woTHz=len(y), n_withTHz=len(x), median_woTHz=y.median(), median_withTHz=x.median(),
                cliffs_delta=d, p_mannwhitney_pooled=p, **{f'p_{ex}': v for ex, v in per_exp.items()},
                n_single_tile=len(xs) + len(ys), median_woTHz_single_tile=ys.median(), median_withTHz_single_tile=xs.median(), p_pooled_single_tile=p_ns)

def make(df, group, title, path, exps):
    sub = df[df.leading_edge] if group == 'edge' else df[~df.leading_edge]
    ms = [(m, l, yl, r) for m, l, yl, r in METRICS if m in sub]
    ncol = 4; nrow = int(np.ceil(len(ms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.6 * nrow))
    rows = []
    for ax, (m, l, yl, r) in zip(axes.ravel(), ms):
        rows.append(panel(ax, sub, m, l, yl, r))
    for ax in axes.ravel()[len(ms):]: ax.set_axis_off()
    handles = [Line2D([], [], marker=MARK[k], ls='', color='#52514e', label=ex) for k, ex in enumerate(exps)] + \
              [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in ['woTHz', 'withTHz']]
    fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(path, dpi=130); plt.close(fig)
    return pd.DataFrame(rows)

ABS = [('actin_mean', 'F-actin 平均強度 / 細胞\n(背景差引き後の生カウント)'), ('actin_total', 'F-actin 積算量 / 細胞\n(生カウント × 画素)'),
       ('actin_front_rear_ratio', 'F-actin 前方/後方 強度比')]

def make_abs(df, path, exps):
    """Absolute (per-experiment) F-actin counts: experiments are not pooled because exposure / staining differ between days."""
    groups = [(ex, c) for ex in exps for c in ['woTHz', 'withTHz']]
    fig, axes = plt.subplots(2, len(ABS) + 1, figsize=(4.4 * (len(ABS) + 1), 7.2))
    rows = []
    # last column: wound background per source tile (raw counts; tiles with >= 2000 wound pixels), actin (top) and Hoechst (bottom)
    if TILE_BG:
        tb = pd.concat(TILE_BG); tb = tb[tb.n_wound_px >= 2000]
        for r, ch in enumerate(['actin', 'hoechst']):
            ax = axes[r, -1]
            for j, (ex, cond) in enumerate(groups):
                v = tb[(tb.experiment == ex) & (tb.condition == cond) & (tb.channel == ch)]
                for side, mk in [('Up', '^'), ('Down', 'v')]:
                    vv = v[v.image.str.contains(side)]
                    ax.scatter(np.full(len(vv), j) + (0.12 if side == 'Up' else -0.12), vv.background, marker=mk, s=28, color=COL[cond], edgecolors='white', linewidths=0.6, zorder=3)
                if len(v): ax.hlines(v.background.median(), j - 0.3, j + 0.3, color='#0b0b0b', lw=1.5, zorder=2)
            ax.set_xticks(range(len(groups))); ax.set_xticklabels([f'{ex}\n{LABEL[c]}' for ex, c in groups], fontsize=8)
            ax.set_title(f'創傷領域の背景, タイルごと: {"F-actin (PH)" if ch == "actin" else "Hoechst (HO)"}\n(生カウント; ▲ Up, ▼ Down)', fontsize=9.5, loc='left'); ax.grid(axis='x', visible=False)
    else:
        for ax in axes[:, -1]: ax.set_axis_off()
    for r, (gname, sub) in enumerate([('先端細胞', df[df.leading_edge]), ('後続細胞', df[~df.leading_edge])]):
        for ax, (m, lab) in zip(axes[r, :len(ABS)], ABS):
            for j, (ex, cond) in enumerate(groups):
                v = sub[(sub.experiment == ex) & (sub.condition == cond)][m].dropna().values
                rng = np.random.default_rng(j)
                ax.scatter(j + rng.uniform(-0.25, 0.25, len(v)), v, s=9, marker=MARK[exps.index(ex)], color=COL[cond], alpha=0.5, linewidths=0, zorder=3)
                if len(v):
                    ax.boxplot(v, positions=[j], widths=0.6, showfliers=False, whis=(5, 95), zorder=4, medianprops=dict(color='#0b0b0b', lw=1.8),
                               boxprops=dict(color='#0b0b0b', lw=1.0), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
            txt = []
            for k, ex in enumerate(exps):
                x = sub[(sub.experiment == ex) & (sub.condition == 'withTHz')][m].dropna(); y = sub[(sub.experiment == ex) & (sub.condition == 'woTHz')][m].dropna()
                if len(x) > 2 and len(y) > 2:
                    pv = stats.mannwhitneyu(x, y).pvalue; dl = cliffs(x, y)
                    txt.append(f'{ex}: {y.median():.3g} vs {x.median():.3g}, p={pv:.2g}, δ={dl:+.2f}')
                    rows.append(dict(group=gname, metric=lab.replace('\n', ' '), experiment=ex, n_woTHz=len(y), n_withTHz=len(x), median_woTHz=y.median(), median_withTHz=x.median(),
                                     ratio_with_over_wo=x.median() / y.median() if y.median() else np.nan, cliffs_delta=dl, p_mannwhitney=pv))
            ax.set_xticks(range(len(groups))); ax.set_xticklabels([f'{ex}\n{LABEL[c]}' for ex, c in groups], fontsize=8)
            ax.set_title(f'{gname}: {lab}', fontsize=9.5, loc='left'); ax.grid(axis='x', visible=False)
            if m == 'actin_front_rear_ratio': ax.axhline(1, color='#0b0b0b', lw=0.7, ls='--'); ax.set_ylim(0.5, 1.8)
            else: ax.set_ylim(0, np.nanpercentile(sub[m], 99) * 1.05)
            if txt: ax.text(0.98, 0.98, '\n'.join(txt), transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
    fig.suptitle('F-actin 強度 (ゲイン補正なしの生タイルから再構成, 背景 = タイルごとの創傷中央値)。実験日ごとに比較 (露光条件が日で異なるためプールしない)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(path, dpi=130); plt.close(fig)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    out = sys.argv[1]; exps = {}
    for a in sys.argv[2:]:
        k, v = a.split('='); exps[k] = v.split(',')
    os.makedirs(out, exist_ok=True)
    df = load(exps); df.to_csv(os.path.join(out, 'cells_pooled.csv'), index=False)
    T1 = make(df, 'edge', '先端細胞 (創傷に接する細胞), 細胞 1 個 = 1 点, 4 実験プール (マーカー = 実験日)。箱 = 四分位, ひげ = 5–95%, MW = Mann–Whitney U, δ = Cliff\'s delta',
              os.path.join(out, 'fig9_cells_edge.png'), list(exps))
    T2 = make(df, 'follower', '後続細胞 (創傷に接しない細胞), 細胞 1 個 = 1 点, 4 実験プール (マーカー = 実験日)',
              os.path.join(out, 'fig9b_cells_follower.png'), list(exps))
    T1.insert(0, 'group', 'edge'); T2.insert(0, 'group', 'follower')
    pd.concat([T1, T2]).to_csv(os.path.join(out, 'cell_level_tests.csv'), index=False, float_format='%.4g')
    pd.set_option('display.width', 250); print(pd.concat([T1, T2]).round(3).to_string())
    T3 = make_abs(df, os.path.join(out, 'fig10_actin_raw_counts.png'), list(exps))
    T3.to_csv(os.path.join(out, 'actin_raw_counts_tests.csv'), index=False, float_format='%.4g'); print(T3.round(3).to_string())
