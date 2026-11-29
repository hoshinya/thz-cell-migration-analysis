"""Experiment-level (n = 4) and sheet-level (n = 8) tests of THz vs control for the main per-cell metrics. Usage: python wh_reptests.py <merge dir>"""
import sys, pandas as pd, numpy as np
from scipy import stats
d = sys.argv[1]
M = pd.read_csv(f'{d}/cells_merged_norm.csv'); FB = pd.read_csv(f'{d}/fibre_cells_merged.csv'); BR = pd.read_csv(f'{d}/branch_cells_merged.csv')
for X in (FB, BR): X['group'] = np.where(X.leading_edge, 'edge', 'follower')
rows = []
def unit_test(df, metric, mask, label, kind='ratio'):
    g = df[mask] if mask is not None else df
    u = g.groupby(['experiment', 'side', 'condition'])[metric].mean().unstack('condition').dropna()
    dd = np.log(u.withTHz / u.woTHz) if kind == 'ratio' else u.withTHz - u.woTHz
    e = g.groupby(['experiment', 'condition'])[metric].mean().unstack('condition')
    de = np.log(e.withTHz / e.woTHz) if kind == 'ratio' else e.withTHz - e.woTHz
    f = (lambda v: np.exp(v)) if kind == 'ratio' else (lambda v: v)
    n = g.groupby(['experiment', 'condition']).size().unstack('condition')
    rows.append(dict(metric=label, kind=kind, per_exp=' / '.join(f'{f(v):.3f}' for v in de.values), exp_effect=f(de.mean()), p_t_exps=stats.ttest_1samp(de, 0).pvalue,
                     n_pos_exps=int((de > 0).sum()), sheet_effect=f(dd.mean()), sheet_pos=f'{int((dd > 0).sum())}/{len(dd)}', p_t_sheets=stats.ttest_1samp(dd, 0).pvalue,
                     n_cells_off=' / '.join(str(int(v)) for v in n.woTHz.values), n_cells_on=' / '.join(str(int(v)) for v in n.withTHz.values)))
for gname in ['edge', 'follower']:
    unit_test(M, 'actin_mean', M.group == gname, f'F-actin mean, {gname}'); unit_test(M, 'actin_total', M.group == gname, f'F-actin total, {gname}')
    unit_test(M, 'area_um2', M.group == gname, f'area, {gname}')
unit_test(M, 'actin_front_rear_ratio', M.group == 'edge', 'front/rear, edge'); unit_test(M, 'nuc_hoechst_mean', M.group == 'follower', 'Hoechst nuc, follower')
unit_test(M, 'nuc_hoechst_mean', M.group == 'edge', 'Hoechst nuc, edge')
for m in ['fibre_order', 'fibre_align_migration', 'coherency_mean']:
    for gname in ['edge', 'follower']: unit_test(FB, m, FB.group == gname, f'{m}, {gname}', kind='diff')
unit_test(FB, 'fibre_length_per_area', FB.group == 'follower', 'fibre length/area, follower')
unit_test(BR, 'junctions_per_100um', BR.group == 'edge', 'junctions/100um 20x, edge'); unit_test(BR, 'segment_len_mean_um', BR.group == 'edge', 'segment len 20x, edge')
R = pd.DataFrame(rows); R.to_csv(f'{d}/replication_unit_tests.csv', index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(R.round(4).to_string())
