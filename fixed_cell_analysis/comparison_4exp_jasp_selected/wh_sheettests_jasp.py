"""1022 only: Jasp 10 nM (and THz) vs Cont with each Up / Down sheet as one sample (2 vs 2, Student t on ln(sheet mean), df = 2).
Usage: python wh_sheettests_jasp.py <selected-cell merge dir> <all-cell merge dir> <out dir>"""
import sys, numpy as np, pandas as pd
from scipy import stats
sel, allc, out = sys.argv[1:4]
J = pd.read_csv(f'{sel}/jasp_cells.csv'); J['group'] = np.where(J.leading_edge, 'edge', 'follower')
A = pd.read_csv(f'{allc}/arealevel_images.csv'); A = A[A.experiment == 'Exp4']
rows = []
def t(S, label):
    S = S.sort_values(['condition', 'side'])
    c = np.log(S[S.condition == 'woTHz'].value.values)
    for cond, nm in [('Jasp', 'Jasp 10 nM vs Cont'), ('withTHz', 'THz vs Cont')]:
        x = np.log(S[S.condition == cond].value.values)
        if len(x) < 2: continue
        r = stats.ttest_ind(x, c); rows.append(dict(metric=label, comparison=nm, ratio=np.exp(x.mean() - c.mean()), p_t_2vs2=r.pvalue,
                                                    sheets_cond_Down_Up=' / '.join(f'{v:.4g}' for v in np.exp(x)), sheets_Cont_Down_Up=' / '.join(f'{v:.4g}' for v in np.exp(c))))
for g, gj in [('edge', '先端'), ('follower', '後続')]:
    for m, mj in [('actin_mean', 'F-actin 面積あたり強度'), ('actin_total', 'F-actin 細胞あたり総量'), ('area_um2', '細胞面積'), ('nuc_hoechst_mean', 'Hoechst 核内平均')]:
        S = J[J.group == g].groupby(['condition', 'side'])[m].mean().rename('value').reset_index(); t(S, f'{gj}: {mj}')
for c, cj in [('foll_ph_per_area', '後続: F-actin 面積あたり（マスクなし）'), ('foll_ho_nuc', '後続: Hoechst（マスクなし）'), ('foll_nuclei_per_mm2', '後続: 核密度')]:
    S = A.assign(condition=A.condition.replace({'Cont': 'woTHz'}))[['condition', 'side', c]].rename(columns={c: 'value'}); t(S, cj)
R = pd.DataFrame(rows); R.to_csv(f'{out}/sheet_level_tests_jasp1022.csv', index=False, float_format='%.4g')
pd.set_option('display.width', 250); print(R.round(4).to_string())
