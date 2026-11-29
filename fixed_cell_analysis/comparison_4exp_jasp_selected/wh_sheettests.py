"""THz vs control tests with each Up / Down sheet (separately seeded culture-insert well) as one sample.
Sheet value = mean over the (selected) cells of that sheet, or the sheet-level (mask-free) value.
Main test (block design): y_sheet = experiment + THz + error, OLS, n = 16 sheets (8 THz, 8 control), df = 11;
  y = ln(value) for 'ratio' metrics (effect = THz / control, geometric), y = value for 'diff' metrics (effect = THz - control).
Also reported for comparison:
  - experiment-level t-test (n = 4; ln values of the two sheets of a dish averaged first, so it differs slightly from replication_unit_tests.csv,
    where all cells of a dish are pooled), df = 3
  - side-paired t-test (THz Up vs control Up, THz Down vs control Down), n = 8 pairs, df = 7
  - dish check: F = MS(experiment x THz) / MS(Up vs Down within dish), df = (3, 8). A large F (small p) means the THz effect differs
    between experiments more than Up and Down differ inside one dish, i.e. dish-level variation that n = 8 would ignore.
Usage: python wh_sheettests.py <selected-cell merge dir> <all-cell merge dir (arealevel_*)> <out dir>"""
import sys, os, numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
sel, allc, out = sys.argv[1:4]
M = pd.read_csv(f'{sel}/cells_merged_norm.csv'); FB = pd.read_csv(f'{sel}/fibre_cells_merged.csv'); BR = pd.read_csv(f'{sel}/branch_cells_merged.csv')
PR = pd.read_csv(f'{sel}/protrusions20x_edge_cells_merged.csv'); FS = pd.read_csv(f'{sel}/field_summary.csv')
for X in (FB, BR): X['group'] = np.where(X.leading_edge, 'edge', 'follower')
EXP = {'20260910': 'Exp1', '20260914': 'Exp2', '20260919': 'Exp3', '20261022': 'Exp4', 'Exp1': 'Exp1', 'Exp2': 'Exp2', 'Exp3': 'Exp3', 'Exp4': 'Exp4'}
rows, sheets = [], []

def test(S, label, kind, source, ncells=None):
    """S: DataFrame with experiment, condition (withTHz / woTHz), side, value (one row per sheet)"""
    S = S.dropna(subset=['value']).copy(); S['experiment'] = S.experiment.astype(str).map(EXP)
    S = S[S.condition.isin(['withTHz', 'woTHz'])]
    S['thz'] = (S.condition == 'withTHz').astype(int); S['y'] = np.log(S.value) if kind == 'ratio' else S.value
    f = np.exp if kind == 'ratio' else (lambda v: v)
    r = smf.ols('y ~ C(experiment) + thz', S).fit(); b, se = r.params['thz'], r.bse['thz']; lo, hi = r.conf_int().loc['thz']
    # dish check (needs both sides in every experiment x condition)
    cnt = S.groupby(['experiment', 'thz']).size()
    if (cnt == 2).all() and len(cnt) == 2 * S.experiment.nunique():
        rf = smf.ols('y ~ C(experiment) * thz', S).fit(); k = S.experiment.nunique() - 1
        F = ((r.ssr - rf.ssr) / k) / (rf.ssr / rf.df_resid); pF = stats.f.sf(F, k, rf.df_resid); ms_in = rf.ssr / rf.df_resid; ms_int = (r.ssr - rf.ssr) / k
    else: F = pF = ms_in = ms_int = np.nan
    e = S.groupby(['experiment', 'thz']).y.mean().unstack(); de = (e[1] - e[0]).dropna()
    u = S.pivot_table(index=['experiment', 'side'], columns='thz', values='y'); dd = (u[1] - u[0]).dropna()
    cm = S[S.thz == 0].groupby('experiment').y.mean(); above = int((S[S.thz == 1].y.values > S[S.thz == 1].experiment.map(cm).values).sum())
    rows.append(dict(source=source, metric=label, kind=kind, n_sheets_THz=int(S.thz.sum()), n_sheets_ctrl=int((S.thz == 0).sum()),
                     effect_sheets=f(b), ci_lo=f(lo), ci_hi=f(hi), df=int(r.df_resid), p_sheets=r.pvalues['thz'],
                     THz_sheets_above_ctrl_mean=f'{above}/{int(S.thz.sum())}',
                     effect_exps_from_sheets=f(de.mean()), per_exp_from_sheets=' / '.join(f'{f(v):.3f}' for v in de.values), p_exps_from_sheets=stats.ttest_1samp(de, 0).pvalue if len(de) > 1 else np.nan,
                     p_side_paired=stats.ttest_1samp(dd, 0).pvalue if len(dd) > 1 else np.nan,
                     dish_F=F, dish_p=pF, ms_within_dish=ms_in, ms_exp_x_THz=ms_int, n_cells_per_sheet=ncells))
    sheets.append(S.assign(metric=label, source=source)[['source', 'metric', 'experiment', 'condition', 'side', 'value']])

def cellmetric(D, metric, mask, label, kind='ratio', source='cell masks (selected cells)'):
    g = D[mask]; S = g.groupby(['experiment', 'condition', 'side'])[metric].agg(value='mean', n='size').reset_index()
    test(S, label, kind, source, ncells=f'{int(S.n.min())}-{int(S.n.max())}')

for gname, jp in [('edge', '先端'), ('follower', '後続')]:
    m = M.group == gname
    cellmetric(M, 'actin_mean', m, f'{jp}: F-actin 面積あたり強度'); cellmetric(M, 'actin_total', m, f'{jp}: F-actin 細胞あたり総量')
    cellmetric(M, 'area_um2', m, f'{jp}: 細胞面積'); cellmetric(M, 'nuc_hoechst_mean', m, f'{jp}: Hoechst 核内平均')
cellmetric(M, 'actin_front_rear_ratio', M.group == 'edge', '先端: F-actin 前方/後方比')
for m_, jp in [('fibre_order', '線維配向秩序'), ('coherency_mean', 'coherency'), ('fibre_align_migration', '線維の移動軸配向 <cos2θ>')]:
    for gname, gj in [('edge', '先端'), ('follower', '後続')]: cellmetric(FB, m_, FB.group == gname, f'{gj}: {jp}', kind='diff')
cellmetric(FB, 'fibre_length_per_area', FB.group == 'follower', '後続: 線維骨格長/面積')
for gname, gj in [('edge', '先端'), ('follower', '後続')]:
    cellmetric(BR, 'junctions_per_100um', BR.group == gname, f'{gj}: 20x 分岐点 / 骨格 100 µm'); cellmetric(BR, 'segment_len_mean_um', BR.group == gname, f'{gj}: 20x 分岐間セグメント長')
cellmetric(PR, 'protrusions_per_100um', PR.condition.notna(), '先端: 20x 自由端の突起 / 100 µm', kind='ratio')
# polarity (sheet summaries of the selected cells)
for c, jp, kind in [('edge_Rbar', '先端: 極性角の集中度 R̄', 'diff'), ('edge_toward45', '先端: 創傷方向 ±45° の割合', 'diff'), ('edge_offset_along', '先端: 核→重心オフセット', 'diff'),
                    ('edge_aspect', '先端: アスペクト比', 'ratio'), ('edge_align_cos2', '先端: 長軸配向 cos2θ', 'diff'), ('follower_Rbar', '後続: R̄', 'diff')]:
    test(FS.rename(columns={c: 'value'})[['experiment', 'condition', 'side', 'value']], jp, kind, 'sheet summary (selected cells)')
# mask-free sheet values (not affected by the selection)
A = pd.read_csv(f'{allc}/arealevel_images.csv'); A = A[A.condition != 'Jasp']
for c, jp in [('foll_ph_per_area', '後続: F-actin 面積あたり（マスクなし）'), ('foll_nuclei_per_mm2', '後続: 核密度'), ('foll_ho_nuc', '後続: Hoechst（マスクなし）')]:
    test(A.rename(columns={c: 'value'})[['experiment', 'condition', 'side', 'value']], jp, 'ratio', 'mask-free sheet')
# density-adjusted mask-free per-area: ANCOVA ln(PH/area) ~ experiment + THz + ln(density), sheets as samples
S = A.assign(thz=(A.condition == 'withTHz').astype(int), y=np.log(A.foll_ph_per_area), lx=np.log(A.foll_nuclei_per_mm2))
r = smf.ols('y ~ C(experiment) + thz + lx', S).fit(); s = r.params['lx']; lo, hi = r.conf_int().loc['thz']
S['adj'] = S.y - s * S.lx; e = S.groupby(['experiment', 'thz']).adj.mean().unstack(); de = e[1] - e[0]
u = S.pivot_table(index=['experiment', 'side'], columns='thz', values='adj'); dd = u[1] - u[0]
cm = S[S.thz == 0].groupby('experiment').adj.mean(); above = int((S[S.thz == 1].adj.values > S[S.thz == 1].experiment.map(cm).values).sum())
rows.append(dict(source='mask-free sheet', metric=f'後続: F-actin 面積あたり（マスクなし・密度補正, 傾き {s:.2f}）', kind='ratio', n_sheets_THz=8, n_sheets_ctrl=8,
                 effect_sheets=np.exp(r.params['thz']), ci_lo=np.exp(lo), ci_hi=np.exp(hi), df=int(r.df_resid), p_sheets=r.pvalues['thz'], THz_sheets_above_ctrl_mean=f'{above}/8',
                 effect_exps_from_sheets=np.exp(de.mean()), per_exp_from_sheets=' / '.join(f'{np.exp(v):.3f}' for v in de.values), p_exps_from_sheets=stats.ttest_1samp(de, 0).pvalue, p_side_paired=stats.ttest_1samp(dd, 0).pvalue))
# 60x (Exp2-4): filopodia tips per 100 um of edge, junctions per 100 um skeleton in the 0-20 um band
FT = pd.read_csv(f'{sel}/filopodia_merged_tests.csv'); FT = FT[FT.data == '60x image']
FT = FT.assign(experiment=FT.image.str[:8]); test(FT[['experiment', 'condition', 'side', 'value']], '60x: フィロポディア / 縁 100 µm', 'ratio', '60x image')
B6 = pd.read_csv(f'{sel}/branch_images60.csv'); B6 = B6[B6.band == '0-20um'].copy(); B6['side'] = B6.image.str.split('_').str[1]
test(B6.rename(columns={'junctions_per_100um': 'value'})[['experiment', 'condition', 'side', 'value']], '60x: 分岐点 / 骨格 100 µm（縁 0–20 µm）', 'ratio', '60x image')
R = pd.DataFrame(rows); R.to_csv(f'{out}/sheet_level_tests.csv', index=False, float_format='%.4g')
pd.concat(sheets).to_csv(f'{out}/sheet_values.csv', index=False, float_format='%.5g')
pd.set_option('display.width', 300); pd.set_option('display.max_colwidth', 60)
print(R[['metric', 'kind', 'n_sheets_THz', 'effect_sheets', 'ci_lo', 'ci_hi', 'p_sheets', 'THz_sheets_above_ctrl_mean', 'effect_exps_from_sheets', 'p_exps_from_sheets', 'p_side_paired', 'dish_F', 'dish_p', 'n_cells_per_sheet']].round(4).to_string())
