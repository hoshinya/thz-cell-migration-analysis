"""Plots + tests for the edge-distance profiles (wh_edgeprofile.py). 20x: edge cells of 3 experiments (cell = unit);
60x: 50-um bins of 2 experiments (bin = unit). Usage: python wh_edgeprofile_plot.py <out_dir>"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LABEL = {'woTHz': 'THz なし', 'withTHz': 'THz あり'}
ECOL = {'20260910': '#6c757d', '20260914': '#2a9d8f', '20260919': '#9b5de5', '20261022': '#e07a1f'}; ELS = {'20260910': '--', '20260914': '-', '20260919': '-.', '20261022': ':'}
SRC20 = {'20260910': 'wh4/edge20_0910', '20260914': 'wh4/edge20_0914', '20260919': 'wh4/edge20_0919', '20261022': 'wh4/edge20_1022f'}
SRC60 = {'20260914': 'wh4/edge60_0914', '20260919': 'wh4/edge60_0919', '20261022': 'wh4/edge60_1022f'}
ZONES = [('縁 0–2 µm', 0, 2), ('ラメラ 2–10 µm', 2, 10), ('内部 10–30 µm', 10, 30)]
out = sys.argv[1]; os.makedirs(out, exist_ok=True); RNG = np.random.default_rng(0)

def load(src, unit_cols, tag):
    parts = []
    for e, d in src.items():
        c = pd.read_csv(os.path.join(d, f'edge_profile{tag}_{"cells" if tag == "20" else "bins"}.csv'))
        if 'touches_border' in c: c = c[~c.touches_border]
        c['experiment'] = e
        # normalise intensity by the OFF mean over all bands >= 0 of that experiment (area-weighted)
        ref = c[(c.condition == 'woTHz') & (c.band_lo >= 0)]; c['actin_rel'] = c.actin_mean / (np.average(ref.actin_mean, weights=ref.area_um2))
        parts.append(c)
    C = pd.concat(parts, ignore_index=True)
    C['skel_den'] = C.skeleton_um / C.area_um2; C['par_den'] = C.par_um / C.area_um2; C['perp_den'] = C.perp_um / C.area_um2
    C['par_frac'] = np.where(C.skeleton_um > 0, C.par_um / C.skeleton_um, np.nan)
    C['unit'] = C[unit_cols].astype(str).agg('|'.join, axis=1); C['bc'] = (C.band_lo + C.band_hi) / 2
    return C

def boot_ratio(x, y, n=1000):
    """ratio of means ON/OFF with bootstrap CI"""
    x, y = np.asarray(x, float), np.asarray(y, float); x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if len(x) < 3 or len(y) < 3 or y.mean() <= 0: return np.nan, np.nan, np.nan
    r = x.mean() / y.mean(); b = [RNG.choice(x, len(x)).mean() / RNG.choice(y, len(y)).mean() for _ in range(n)]
    return r, *np.percentile(b, [2.5, 97.5])

def profile_panel(ax, C, m, ylab, title, exps, ylim=None):
    for e in exps:
        for cond in ['woTHz', 'withTHz']:
            g = C[(C.experiment == e) & (C.condition == cond) & (C.band_lo >= 0)].groupby('bc')[m].agg(['mean', 'sem']).reset_index()
            ax.errorbar(g.bc, g['mean'], yerr=g['sem'], color=COL[cond], ls=ELS[e], lw=1.3, marker='o', ms=3, capsize=0, alpha=0.9)
    ax.set_xscale('log'); ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('自由端からの距離 (µm, 帯の中心)'); ax.set_ylabel(ylab); ax.set_title(title, fontsize=9.5, loc='left')
    if ylim: ax.set_ylim(*ylim)

def ratio_panel(ax, C, m, ylab, title, exps, rows, tag, ylim):
    for e in exps:
        g = C[(C.experiment == e)]; xs, rs, lo, hi = [], [], [], []
        for bc, gb in g.groupby('bc'):
            x = gb[gb.condition == 'withTHz'][m]; y = gb[gb.condition == 'woTHz'][m]; r, l, h = boot_ratio(x, y)
            p = stats.mannwhitneyu(x.dropna(), y.dropna()).pvalue if x.notna().sum() > 2 and y.notna().sum() > 2 else np.nan
            rows.append(dict(figure=tag, metric=m, experiment=e, band_lo=gb.band_lo.iloc[0], band_hi=gb.band_hi.iloc[0], n_woTHz=y.notna().sum(), n_withTHz=x.notna().sum(),
                             mean_woTHz=y.mean(), mean_withTHz=x.mean(), ratio=r, ci_lo=l, ci_hi=h, p_mannwhitney=p))
            if gb.band_lo.iloc[0] < 0 or np.isnan(r): continue
            xs.append(bc); rs.append(r); lo.append(l); hi.append(h)
        xs, rs, lo, hi = map(np.array, (xs, rs, lo, hi))
        ax.plot(xs, rs, ls=ELS[e], color=ECOL[e], lw=1.5, marker='o', ms=3.5, label=e); ax.fill_between(xs, lo, hi, color=ECOL[e], alpha=0.12, lw=0)
    ax.axhline(1, color='#0b0b0b', lw=0.8); ax.set_xscale('log'); ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('自由端からの距離 (µm)'); ax.set_ylabel(ylab); ax.set_title(title, fontsize=9.5, loc='left'); ax.set_ylim(*ylim); ax.legend(fontsize=8, frameon=False, loc='upper right')

rows = []
C20 = load(SRC20, ['experiment', 'image', 'label'], '20'); C20.to_csv(os.path.join(out, 'edge_profile20_cells_merged.csv'), index=False, float_format='%.5g')
C60 = load(SRC60, ['experiment', 'image', 'bin'], '60'); C60.to_csv(os.path.join(out, 'edge_profile60_bins_merged.csv'), index=False, float_format='%.5g')
fig, axes = plt.subplots(2, 5, figsize=(25, 9.6))
for r, (C, exps, tag, unit) in enumerate([(C20, list(SRC20), '20x', '先端細胞 1 個 = 1 単位, 4 実験'), (C60, list(SRC60), '60x', '縁に沿った 50 µm 区間 = 1 単位, 0914 + 0919 + 1022')]):
    profile_panel(axes[r, 0], C, 'actin_rel', 'F-actin 強度 (各実験の THz なし 先端細胞平均 = 1)', f'{tag}: F-actin 強度の距離プロファイル ({unit})', exps, (0, 2.2 if tag == '20x' else 2.6))
    ratio_panel(axes[r, 1], C, 'actin_mean', '強度比 あり / なし', f'{tag}: 強度の増加率 (帯ごと, 95% CI)', exps, rows, tag, (0.6, 2.2))
    profile_panel(axes[r, 2], C, 'par_den', '縁に平行な骨格長 / 面積 (µm/µm²)', f'{tag}: 縁に平行な線維 (<30°) の密度', exps, None)
    ratio_panel(axes[r, 3], C, 'par_den', '密度比 あり / なし', f'{tag}: 平行線維密度の増加率 (帯ごと, 95% CI)', exps, rows, tag, (0.4, 2.0))
    profile_panel(axes[r, 4], C, 'cos2d_mean', '⟨cos 2Δ⟩ (1 = 縁に平行, −1 = 垂直)', f'{tag}: 線維の向き (局所の縁に対して)', exps, (-0.3, 1.0))
    if tag == '20x':
        axes[r, 2].axvspan(0.3, 1.0, color='#f0f0f0', zorder=0); axes[r, 4].axvspan(0.3, 1.0, color='#f0f0f0', zorder=0); axes[r, 3].axvspan(0.3, 1.0, color='#f0f0f0', zorder=0)
        axes[r, 2].text(0.35, axes[r, 2].get_ylim()[1] * 0.95, '0–1 µm: 骨格なし\n(マスク 3 px 侵食)', fontsize=7, va='top', color='#52514e')
handles = [Line2D([], [], color=COL[c], lw=2, label=LABEL[c]) for c in ['woTHz', 'withTHz']] + [Line2D([], [], color='#52514e', ls=ELS[e], lw=1.3, label=e) for e in SRC20]
fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9.5)
fig.suptitle('自由端からの距離で分解した F-actin: 増えた縁に平行な構造は細胞の縁 (0–2 µm) か内部 (2–10 µm のラメラ / 10 µm 以深) か  (Δ = 線維と局所の縁の接線のなす角, 平均 ± SE)', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(os.path.join(out, 'fig17_edge_profile.png'), dpi=120); plt.close(fig)

# ---- zone summary (per unit: area-weighted pooling of bands into zones), tests per experiment
zrows = []
for C, exps, tag in [(C20, list(SRC20), '20x'), (C60, list(SRC60), '60x')]:
    for zname, lo, hi in ZONES:
        z = C[(C.band_lo >= lo) & (C.band_hi <= hi)]
        agg = z.groupby(['experiment', 'condition', 'unit']).apply(lambda g: pd.Series(dict(
            actin=np.average(g.actin_mean, weights=g.area_um2), actin_rel=np.average(g.actin_rel, weights=g.area_um2), par_den=g.par_um.sum() / g.area_um2.sum(),
            skel_den=g.skeleton_um.sum() / g.area_um2.sum(), par_frac=g.par_um.sum() / g.skeleton_um.sum() if g.skeleton_um.sum() > 0 else np.nan,
            cos2d=np.average(g.cos2d_mean.fillna(0), weights=np.maximum(g.n_skel_px, 1e-9)) if g.n_skel_px.sum() > 0 else np.nan))).reset_index()
        for m in ['actin', 'par_den', 'skel_den', 'par_frac', 'cos2d']:
            for e in exps + ['pooled']:
                a = agg if e == 'pooled' else agg[agg.experiment == e]
                x = a[a.condition == 'withTHz'][m if m != 'actin' or e != 'pooled' else 'actin_rel'].dropna(); y = a[a.condition == 'woTHz'][m if m != 'actin' or e != 'pooled' else 'actin_rel'].dropna()
                if len(x) < 3 or len(y) < 3: continue
                r, l, h = boot_ratio(x, y); p = stats.mannwhitneyu(x, y).pvalue
                zrows.append(dict(figure=tag, zone=zname, metric=m, experiment=e, n_woTHz=len(y), n_withTHz=len(x), mean_woTHz=y.mean(), mean_withTHz=x.mean(), median_woTHz=y.median(), median_withTHz=x.median(),
                                  ratio=r, ci_lo=l, ci_hi=h, diff=x.mean() - y.mean(), p_mannwhitney=p))
Z = pd.DataFrame(zrows); Z.to_csv(os.path.join(out, 'edge_zone_tests.csv'), index=False, float_format='%.4g')
pd.DataFrame(rows).to_csv(os.path.join(out, 'edge_band_tests.csv'), index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(Z[Z.metric.isin(['actin', 'par_den', 'cos2d'])].round(3).to_string())
