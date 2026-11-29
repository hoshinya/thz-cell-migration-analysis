"""60x F-actin profile normalised to each sheet's own cell-body value (area-weighted mean over 10-30 um from the free edge = 1),
so that only the shape of the profile is compared. Reads edge60_profile_sheets_long.csv; writes edge60_profile_shape_wide.csv,
edge60_shape_zone_tests.csv and fig20b_edge60_shape_profiles.png. Usage: python wh_edge60_shape.py <dir>"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats
import statsmodels.formula.api as smf
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834', 'Jasp': '#2a9d8f'}; LAB = {'woTHz': 'THz なし', 'withTHz': 'THz あり', 'Jasp': 'Jasp 10 nM'}
d = sys.argv[1]; L = pd.read_csv(os.path.join(d, 'edge60_profile_sheets_long.csv'), dtype={'experiment': str})
body = L[(L.band_lo >= 10) & (L.band_hi <= 30)].groupby('sheet_cond' if 'sheet_cond' in L else ['condition', 'sheet']).apply(lambda g: np.average(g.actin_mean, weights=g.area_um2)).rename('body')
L = L.merge(body.reset_index(), on=['condition', 'sheet']); L['actin_shape'] = L.actin_mean / L.body
W = L[['band_lo', 'band_hi', 'band_center']].drop_duplicates().sort_values('band_lo').reset_index(drop=True)
for cond in ['woTHz', 'withTHz', 'Jasp']:
    sub = L[L.condition == cond]
    for sh in sorted(sub.sheet.unique()): W[f'actin_shape__{cond}__{sh}'] = W.band_lo.map(sub[sub.sheet == sh].set_index('band_lo').actin_shape)
    P = sub.pivot_table(index='band_lo', columns='sheet', values='actin_shape')
    W[f'actin_shape__{cond}__mean'] = W.band_lo.map(P.mean(axis=1)); W[f'actin_shape__{cond}__sem'] = W.band_lo.map(P.std(axis=1, ddof=1) / np.sqrt(P.notna().sum(axis=1)))
W.to_csv(os.path.join(d, 'edge60_profile_shape_wide.csv'), index=False, float_format='%.5g')
# zone tests on the shape-normalised value: 0-2 and 2-10 um relative to the cell body; peak (max over 1.5-4 um bands) / body
rows = []
Z = {}
for zname, lo, hi in [('0-2', 0, 2), ('2-10', 2, 10), ('2-4 (peak region)', 2, 4), ('0-1', 0, 1)]:
    z = L[(L.band_lo >= lo) & (L.band_hi <= hi)].groupby(['experiment', 'condition', 'side', 'sheet']).apply(lambda g: np.average(g.actin_shape, weights=g.area_um2)).rename('v').reset_index(); Z[zname] = z
    t = z[z.condition.isin(['woTHz', 'withTHz'])].copy(); t['thz'] = (t.condition == 'withTHz').astype(int); t['y'] = np.log(t.v)
    r = smf.ols('y ~ C(experiment) + thz', t).fit(); lo_, hi_ = np.exp(r.conf_int().loc['thz'])
    e = t.groupby(['experiment', 'thz']).y.mean().unstack(); de = e[1] - e[0]
    cm = t[t.thz == 0].groupby('experiment').y.mean(); below = int((t[t.thz == 1].y.values < t[t.thz == 1].experiment.map(cm).values).sum())
    j = z[z.experiment == '20261022']; jc = j[j.condition == 'woTHz'].v.values; jj = j[j.condition == 'Jasp'].v.values
    rows.append(dict(zone_um=zname, metric='intensity relative to cell body (10-30 um)', ctrl_mean_of_sheets=np.exp(t[t.thz == 0].y.mean()), thz_mean_of_sheets=np.exp(t[t.thz == 1].y.mean()),
                     ratio_THz=np.exp(r.params['thz']), ci_lo=lo_, ci_hi=hi_, p_6v6=r.pvalues['thz'], per_exp=' / '.join(f'{np.exp(v):.3f}' for v in de.values), THz_sheets_below_ctrl=f'{below}/6',
                     ctrl_sheets=' / '.join(f'{v:.3f}' for v in t[t.thz == 0].v), thz_sheets=' / '.join(f'{v:.3f}' for v in t[t.thz == 1].v),
                     Jasp_vs_Cont_1022=np.exp(np.log(jj).mean() - np.log(jc).mean()), p_Jasp_2v2=stats.ttest_ind(np.log(jj), np.log(jc)).pvalue, jasp_sheets=' / '.join(f'{v:.3f}' for v in jj), cont1022_sheets=' / '.join(f'{v:.3f}' for v in jc)))
T = pd.DataFrame(rows); T.to_csv(os.path.join(d, 'edge60_shape_zone_tests.csv'), index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(T.round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
def panel(ax, conds, title, exps=None):
    sub = L if exps is None else L[L.experiment.isin(exps)]
    for cond in conds:
        s = sub[sub.condition == cond]
        for sh in sorted(s.sheet.unique()):
            v = s[s.sheet == sh].sort_values('band_lo'); ax.plot(v.band_center, v.actin_shape, '-', color=COL[cond], lw=0.9, alpha=0.45)
        P = s.pivot_table(index='band_center', columns='sheet', values='actin_shape').sort_index()
        ax.errorbar(P.index, P.mean(axis=1), yerr=P.std(axis=1, ddof=1) / np.sqrt(P.notna().sum(axis=1)), fmt='-o', color=COL[cond], lw=2.2, ms=4.5, capsize=2, label=f'{LAB[cond]} 平均 (n = {P.shape[1]} シート) ± SE')
    ax.axhline(1, color='#0b0b0b', lw=0.8, ls='--'); ax.set_xscale('log'); ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.25', '0.5', '1', '2', '5', '10', '20']); ax.set_xlim(0.2, 30); ax.set_ylim(0.3, 1.5)
    ax.set_xlabel('自由端からの距離 (µm, 帯の中心)'); ax.set_ylabel('F-actin 強度 (各シートの細胞体 10–30 µm = 1)'); ax.set_title(title, fontsize=10, loc='left'); ax.legend(fontsize=8, frameon=False, loc='lower right')
panel(axes[0], ['woTHz', 'withTHz'], '(a) 60x プロファイルの形: 各シートを自分の細胞体 (10–30 µm) で規格化, 3 実験 × Up/Down')
panel(axes[1], ['woTHz', 'withTHz', 'Jasp'], '(b) 同, 1022 のみ: Cont / THz / Jasp 10 nM (各 2 シート)', exps=['20261022'])
fig.tight_layout(); fig.savefig(os.path.join(d, 'fig20b_edge60_shape_profiles.png'), dpi=150)
