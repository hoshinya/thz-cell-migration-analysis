"""
Field-level (per image) comparison across experiments. Each image = one field of one well; the unit of replication for
THz vs control is the field (4 per condition = 2 experiments x Up/Down), not the cell.
Usage: python wh_compare.py <out_dir> exp1_name=<polarity_analysis dir>[,<fibre_analysis dir>] exp2_name=...
"""
import os, sys, numpy as np, pandas as pd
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
MARK = ['o', 's', '^', 'D']

def rbar(a):
    a = np.radians(a.dropna()); return float(np.hypot(np.cos(a).mean(), np.sin(a).mean())) if len(a) else np.nan

def field_summary(cells, fibres, exp):
    inc = cells[~cells.touches_border].copy(); inc['group'] = np.where(inc.leading_edge, 'edge', 'follower')
    rows = []
    for img, g in inc.groupby('image'):
        e = g[g.group == 'edge']; fo = g[g.group == 'follower']
        r = dict(experiment=exp, image=img, condition=g.condition.iloc[0], side=g.side.iloc[0], n_edge=len(e), n_follower=len(fo),
                 edge_Rbar=rbar(e.polarity_angle_deg), edge_toward45=float((e.polarity_angle_deg.abs() < 45).mean()),
                 edge_offset_along=e.offset_along_norm.median(), edge_area=e.area_um2.median(), edge_aspect=e.aspect_ratio.median(),
                 edge_solidity=e.solidity.median(), edge_align_cos2=e.align_cos2.median(), edge_nuc_ecc=e.nuc_eccentricity.median(),
                 edge_actin_FR=e.actin_front_rear_ratio.median(), follower_area=fo.area_um2.median(), follower_Rbar=rbar(fo.polarity_angle_deg),
                 edge_dna_rel=e.dna_content_rel.median() if 'dna_content_rel' in e else np.nan,
                 follower_dna_rel=fo.dna_content_rel.median() if 'dna_content_rel' in fo else np.nan)
        if fibres is not None:
            fi = fibres[(fibres.image == img) & (~fibres.touches_border)]; fe = fi[fi.leading_edge]; ff = fi[~fi.leading_edge]
            r.update(edge_fibre_order=fe.fibre_order.median(), edge_fibre_align=fe.fibre_align_migration.median(), edge_coherency=fe.coherency_mean.median(),
                     edge_fibre_density=fe.fibre_length_per_area.median(), edge_puncta=fe.puncta_per_100um2.median(),
                     follower_fibre_order=ff.fibre_order.median(), follower_fibre_align=ff.fibre_align_migration.median())
        rows.append(r)
    return pd.DataFrame(rows)

METRICS = [('edge_Rbar', '先端細胞: 極性角の集中度 R̄'), ('edge_toward45', '先端細胞: 創傷方向を向く割合 (±45°)'),
           ('edge_offset_along', '先端細胞: 核→重心オフセット (移動方向/√面積)'), ('edge_area', '先端細胞: 面積中央値 (µm²)'),
           ('edge_aspect', '先端細胞: アスペクト比'), ('edge_solidity', '先端細胞: solidity'), ('edge_align_cos2', '先端細胞: 長軸配向 cos2θ'),
           ('edge_nuc_ecc', '先端細胞: 核離心率'), ('edge_actin_FR', '先端細胞: F-actin 前方/後方比'), ('edge_dna_rel', '先端細胞: DNA 量 (G1=1)'),
           ('edge_fibre_order', '先端細胞: 線維配向秩序'), ('edge_fibre_align', '先端細胞: 線維の移動軸配向 <cos2θ>'),
           ('edge_coherency', '先端細胞: 構造テンソル coherency'), ('edge_fibre_density', '先端細胞: 線維骨格長/面積'),
           ('follower_area', '後続細胞: 面積中央値 (µm²)'), ('follower_Rbar', '後続細胞: R̄')]

def main(out, exps):
    os.makedirs(out, exist_ok=True)
    fs = []
    for name, dirs in exps.items():
        cells = pd.read_csv(os.path.join(dirs[0], 'cell_measurements.csv'))
        fib = pd.read_csv(os.path.join(dirs[1], 'fibre_measurements.csv')) if len(dirs) > 1 and os.path.exists(os.path.join(dirs[1], 'fibre_measurements.csv')) else None
        fs.append(field_summary(cells, fib, name))
    F = pd.concat(fs, ignore_index=True); F.to_csv(os.path.join(out, 'field_summary.csv'), index=False, float_format='%.4g')
    # field-level tests
    rows = []
    for m, lab in METRICS:
        if m not in F: continue
        x = F[F.condition == 'withTHz'][m].dropna(); y = F[F.condition == 'woTHz'][m].dropna()
        if len(x) < 2 or len(y) < 2: continue
        p = stats.mannwhitneyu(x, y).pvalue
        rows.append(dict(metric=lab, n_fields_withTHz=len(x), n_fields_woTHz=len(y), median_withTHz=x.median(), median_woTHz=y.median(), p_mannwhitney_fields=p))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'field_level_tests.csv'), index=False, float_format='%.4g')
    print(F.round(3).to_string()); print(); print(T.round(3).to_string())
    # figure
    ms = [m for m, _ in METRICS if m in F]
    ncol = 4; nrow = int(np.ceil(len(ms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.3 * nrow))
    exps_list = list(exps.keys())
    for ax, (m, lab) in zip(axes.ravel(), [(m, l) for m, l in METRICS if m in F]):
        for j, cond in enumerate(['woTHz', 'withTHz']):
            for k, ex in enumerate(exps_list):
                g = F[(F.condition == cond) & (F.experiment == ex)]
                ax.scatter(np.full(len(g), j) + (k - 0.5) * 0.18, g[m], marker=MARK[k], s=55, color=COL[cond], edgecolors='white', linewidths=0.8, zorder=3)
            v = F[F.condition == cond][m].dropna()
            if len(v): ax.hlines(v.median(), j - 0.3, j + 0.3, color='#0b0b0b', lw=1.5, zorder=2)
        ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL['woTHz'], LABEL['withTHz']]); ax.set_xlim(-0.6, 1.6)
        ax.set_title(lab, fontsize=9.5, loc='left'); ax.grid(axis='x', visible=False)
        t = T[T.metric == lab]
        if len(t): ax.text(0.98, 0.02, f'p={t.p_mannwhitney_fields.iloc[0]:.2f} (視野 n={int(t.n_fields_withTHz.iloc[0])}+{int(t.n_fields_woTHz.iloc[0])})', transform=ax.transAxes, ha='right', va='bottom', fontsize=8, color='#52514e')
    for ax in axes.ravel()[len(ms):]: ax.set_axis_off()
    handles = [Line2D([], [], marker=MARK[k], ls='', color='#52514e', label=ex) for k, ex in enumerate(exps_list)] + \
              [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in ['woTHz', 'withTHz']]
    fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle('視野単位の比較: 1 点 = 1 視野 (Up または Down) の中央値, 横線 = 条件の中央値。マーカー = 実験日', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(out, 'fig9_field_level_comparison.png'), dpi=130); plt.close(fig)

if __name__ == '__main__':
    out = sys.argv[1]
    exps = {}
    for a in sys.argv[2:]:
        k, v = a.split('='); exps[k] = v.split(',')
    main(out, exps)
