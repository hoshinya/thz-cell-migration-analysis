"""60x free-edge profiles with the cell sheet (Up / Down well) as the unit.
Input: edge_profile60_bins.csv of 0914, 0919, 1022 (50-um bins along the free edge x distance bands 0-30 um from the edge;
       per bin: area, mean background-subtracted phalloidin intensity, fibre-skeleton length, mean cos(2*Delta) over skeleton pixels,
       Delta = angle between the fibre and the local edge tangent: cos2D = +1 parallel to the edge, -1 perpendicular).
Per sheet and band: area-weighted mean intensity, skeleton-length-weighted mean cos2D.
Intensity is divided by the experiment's non-irradiated value (area-weighted mean over 0-30 um of the two control sheets), so the
control sheets of every experiment average ~1 and the 6 sheets of 3 experiments can be overlaid.
Outputs (in <out>): edge60_profile_sheets_long.csv, edge60_profile_sheets_wide.csv, edge60_profile_means.csv, edge60_zone_tests.csv, edge60_zone_sheet_values.csv,
                    fig20_edge60_sheet_profiles.png
Usage: python wh_edge60_sheets.py <out>"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats
import statsmodels.formula.api as smf
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
SRC = {'20260914': 'wh4/edge60_0914', '20260919': 'wh4/edge60_0919', '20261022': 'wh4/edge60_1022'}
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834', 'Jasp': '#2a9d8f'}; LAB = {'woTHz': 'THz なし', 'withTHz': 'THz あり', 'Jasp': 'Jasp 10 nM'}
ZONES = [('0-2', 0, 2), ('2-10', 2, 10), ('10-30', 10, 30), ('0-30', 0, 30)]
out = sys.argv[1]; os.makedirs(out, exist_ok=True)

parts = []
for e, d in SRC.items():
    c = pd.read_csv(os.path.join(d, 'edge_profile60_bins.csv')); c = c[c.band_lo >= 0].copy(); c['experiment'] = e
    ref = c[c.condition == 'woTHz']; c['norm'] = np.average(ref.actin_mean, weights=ref.area_um2)
    parts.append(c)
B = pd.concat(parts, ignore_index=True)
B['wa'] = B.actin_mean * B.area_um2; B['wc'] = B.cos2d_mean.fillna(0) * B.n_skel_px
S = B.groupby(['experiment', 'condition', 'side', 'image', 'band_lo', 'band_hi']).agg(area_um2=('area_um2', 'sum'), wa=('wa', 'sum'), n_skel_px=('n_skel_px', 'sum'), wc=('wc', 'sum'), n_bins=('bin', 'nunique'), norm=('norm', 'first')).reset_index()
S['actin_mean'] = S.wa / S.area_um2; S['actin_rel'] = S.actin_mean / S.norm; S['cos2d'] = np.where(S.n_skel_px > 0, S.wc / S.n_skel_px.replace(0, np.nan), np.nan)
S['band_center'] = (S.band_lo + S.band_hi) / 2; S['sheet'] = S.experiment.str[4:] + '_' + S.side
L = S[['experiment', 'condition', 'side', 'sheet', 'image', 'band_lo', 'band_hi', 'band_center', 'area_um2', 'n_bins', 'actin_mean', 'norm', 'actin_rel', 'n_skel_px', 'cos2d']]
L.to_csv(os.path.join(out, 'edge60_profile_sheets_long.csv'), index=False, float_format='%.5g')
# wide table for Origin: one row per band, one column per sheet, plus means and SEM
W = L[['band_lo', 'band_hi', 'band_center']].drop_duplicates().sort_values('band_lo').reset_index(drop=True)
means = []
for m in ['actin_rel', 'cos2d']:
    for cond in ['woTHz', 'withTHz', 'Jasp']:
        sub = L[L.condition == cond]
        for sh in sorted(sub.sheet.unique()):
            v = sub[sub.sheet == sh].set_index('band_lo')[m]; W[f'{m}__{cond}__{sh}'] = W.band_lo.map(v)
        P = sub.pivot_table(index='band_lo', columns='sheet', values=m)
        W[f'{m}__{cond}__mean'] = W.band_lo.map(P.mean(axis=1)); W[f'{m}__{cond}__sem'] = W.band_lo.map(P.std(axis=1, ddof=1) / np.sqrt(P.notna().sum(axis=1)))
        for lo, row in P.iterrows(): means.append(dict(metric=m, condition=cond, band_lo=lo, n_sheets=int(row.notna().sum()), mean=row.mean(), sd=row.std(ddof=1), sem=row.std(ddof=1) / np.sqrt(row.notna().sum())))
W.to_csv(os.path.join(out, 'edge60_profile_sheets_wide.csv'), index=False, float_format='%.5g')
pd.DataFrame(means).to_csv(os.path.join(out, 'edge60_profile_means.csv'), index=False, float_format='%.5g')
# zone tests: sheet value per zone (area- / skeleton-weighted over the bands in the zone); THz vs control: 6 vs 6 with experiment as block
rows = []; zrows = []
for zname, lo, hi in ZONES:
    z = S[(S.band_lo >= lo) & (S.band_hi <= hi)].groupby(['experiment', 'condition', 'side', 'sheet']).apply(
        lambda g: pd.Series(dict(actin_rel=np.average(g.actin_rel, weights=g.area_um2), cos2d=np.average(g.cos2d.fillna(0), weights=g.n_skel_px) if g.n_skel_px.sum() > 0 else np.nan))).reset_index()
    zrows.append(z.assign(zone_um=zname))
    for m, kind in [('actin_rel', 'ratio'), ('cos2d', 'diff')]:
        t = z[z.condition.isin(['woTHz', 'withTHz'])].copy(); t['thz'] = (t.condition == 'withTHz').astype(int); t['y'] = np.log(t[m]) if kind == 'ratio' else t[m]
        r = smf.ols('y ~ C(experiment) + thz', t).fit(); f = np.exp if kind == 'ratio' else (lambda v: v); lo_, hi_ = r.conf_int().loc['thz']
        e = t.groupby(['experiment', 'thz']).y.mean().unstack(); de = e[1] - e[0]
        cm = t[t.thz == 0].groupby('experiment').y.mean(); above = int((t[t.thz == 1].y.values > t[t.thz == 1].experiment.map(cm).values).sum())
        j = z[(z.experiment == '20261022')]; jc = j[j.condition == 'woTHz'][m].values; jj = j[j.condition == 'Jasp'][m].values
        jas = (np.exp(np.log(jj).mean() - np.log(jc).mean()) if kind == 'ratio' else jj.mean() - jc.mean()) if len(jj) == 2 else np.nan
        pj = stats.ttest_ind(np.log(jj) if kind == 'ratio' else jj, np.log(jc) if kind == 'ratio' else jc).pvalue if len(jj) == 2 else np.nan
        rows.append(dict(zone_um=zname, metric=m, kind=kind, ctrl_mean_of_sheets=f(t[t.thz == 0].y.mean()) if kind == 'ratio' else t[t.thz == 0].y.mean(), thz_mean_of_sheets=f(t[t.thz == 1].y.mean()) if kind == 'ratio' else t[t.thz == 1].y.mean(),
                         effect_THz=f(r.params['thz']), ci_lo=f(lo_), ci_hi=f(hi_), p_6v6=r.pvalues['thz'], df=int(r.df_resid), per_exp=' / '.join(f'{f(v):.3f}' for v in de.values), THz_sheets_above_ctrl=f'{above}/6',
                         Jasp_vs_Cont_1022=jas, p_Jasp_2v2=pj, jasp_sheets=' / '.join(f'{v:.3f}' for v in jj), cont1022_sheets=' / '.join(f'{v:.3f}' for v in jc)))
T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'edge60_zone_tests.csv'), index=False, float_format='%.4g')
pd.concat(zrows)[['zone_um', 'experiment', 'condition', 'side', 'sheet', 'actin_rel', 'cos2d']].to_csv(os.path.join(out, 'edge60_zone_sheet_values.csv'), index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(T.round(4).to_string())

# figure
fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
def panel(ax, m, conds, ylab, title, exps=None):
    sub = L if exps is None else L[L.experiment.isin(exps)]
    for cond in conds:
        s = sub[sub.condition == cond]
        for sh in sorted(s.sheet.unique()):
            v = s[s.sheet == sh].sort_values('band_lo'); ax.plot(v.band_center, v[m], '-', color=COL[cond], lw=0.9, alpha=0.45)
        P = s.pivot_table(index='band_center', columns='sheet', values=m).sort_index()
        ax.errorbar(P.index, P.mean(axis=1), yerr=P.std(axis=1, ddof=1) / np.sqrt(P.notna().sum(axis=1)), fmt='-o', color=COL[cond], lw=2.2, ms=4.5, capsize=2, label=f'{LAB[cond]} 平均 (n = {P.shape[1]} シート) ± SE')
    ax.set_xscale('log'); ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.25', '0.5', '1', '2', '5', '10', '20']); ax.set_xlim(0.2, 30)
    ax.set_xlabel('自由端からの距離 (µm, 帯の中心)'); ax.set_ylabel(ylab); ax.set_title(title, fontsize=10, loc='left'); ax.legend(fontsize=8, frameon=False)
panel(axes[0, 0], 'actin_rel', ['woTHz', 'withTHz'], 'F-actin 強度 (各実験の THz なし 0–30 µm 平均 = 1)', '(a) F-actin 強度プロファイル, 60x: 細い線 = 各シート (3 実験 × Up/Down), 太線 = 平均')
axes[0, 0].axhline(1, color='#0b0b0b', lw=0.8, ls='--')
panel(axes[0, 1], 'actin_rel', ['woTHz', 'withTHz', 'Jasp'], 'F-actin 強度 (1022 の Cont 0–30 µm 平均 = 1)', '(b) 同, 1022 のみ: Cont / THz / Jasp 10 nM (各 2 シート)', exps=['20261022'])
axes[0, 1].axhline(1, color='#0b0b0b', lw=0.8, ls='--')
panel(axes[1, 0], 'cos2d', ['woTHz', 'withTHz'], '⟨cos 2Δ⟩  (+1 = 縁に平行, −1 = 縁に垂直)', '(c) 線維の向き (局所の縁の接線に対して), 60x: 細い線 = 各シート, 太線 = 平均')
axes[1, 0].axhline(0, color='#0b0b0b', lw=0.8, ls='--')
panel(axes[1, 1], 'cos2d', ['woTHz', 'withTHz', 'Jasp'], '⟨cos 2Δ⟩  (+1 = 縁に平行, −1 = 縁に垂直)', '(d) 同, 1022 のみ: Cont / THz / Jasp 10 nM', exps=['20261022'])
axes[1, 1].axhline(0, color='#0b0b0b', lw=0.8, ls='--')
fig.suptitle('60x 画像の自由端プロファイル (シート = 単位)。強度 = 背景差引き後の phalloidin 平均 (帯の面積で重み付け)。線維の向き = 骨格画素の cos 2Δ の平均 (骨格長で重み付け)。', x=0.01, ha='left', fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(out, 'fig20_edge60_sheet_profiles.png'), dpi=150)
print(L.groupby(['condition', 'sheet']).size())
