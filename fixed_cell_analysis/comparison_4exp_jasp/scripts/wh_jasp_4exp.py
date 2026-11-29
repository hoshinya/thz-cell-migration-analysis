"""
20261022 (Cont / THz / Jasp 10 nM): three-condition comparison within one experiment.
Reads the per-experiment outputs of the 1022 run (polarity_analysis_cellpose, fibre_analysis, branch_analysis, filopodia_analysis, edge profile)
and compares THz vs Cont and Jasp vs Cont for every metric used in the THz-vs-sham analysis.
Outputs: fig18_jasp_overview.png, fig18b_jasp_qq.png, fig18c_jasp_edge_profile.png, jasp_tests.csv, jasp_cells.csv
Usage: python wh_jasp.py <out_dir>
"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
CONDS = ['woTHz', 'withTHz', 'Jasp']
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834', 'Jasp': '#2a9d8f'}
LABEL = {'woTHz': 'Cont', 'withTHz': 'THz', 'Jasp': 'Jasp 10 nM'}
SMARK = {'Up': '^', 'Down': 'v'}
Q = np.arange(5, 96, 5); RNG = np.random.default_rng(0); NB = 1000
P = 'wh6/stacks_tiles/polarity_analysis_cellpose'; F = 'wh6/stacks/fibre_analysis'; B20 = 'wh6/stacks/branch_analysis'
X60 = 'wh6/x60_raw'; E20 = 'wh4/edge20_1022'; E60 = 'wh4/edge60_1022'
out = sys.argv[1]; os.makedirs(out, exist_ok=True)

def cliffs(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); return float(np.sign(x[:, None] - y[None, :]).mean()) if len(x) and len(y) else np.nan

def boot_ratio(x, y, nb=NB):
    """bootstrap 95% CI of mean(x)/mean(y)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or len(y) < 3: return (np.nan, np.nan)
    r = np.array([RNG.choice(x, len(x)).mean() / RNG.choice(y, len(y)).mean() for _ in range(nb)])
    return tuple(np.percentile(r, [2.5, 97.5]))

tests = []
def test(block, group, metric, df, col, unit, log=False):
    ref = df[df.condition == 'woTHz'][col].dropna()
    for cond in ['withTHz', 'Jasp']:
        x = df[df.condition == cond][col].dropna()
        if len(x) < 3 or len(ref) < 3: continue
        lo, hi = boot_ratio(x, ref)
        tests.append(dict(block=block, group=group, metric=metric, unit=unit, comparison=f'{LABEL[cond]} vs Cont', n_Cont=len(ref), n_cond=len(x),
                          mean_Cont=ref.mean(), mean_cond=x.mean(), mean_ratio=x.mean() / ref.mean(), ratio_ci_lo=lo, ratio_ci_hi=hi,
                          median_Cont=ref.median(), median_cond=x.median(), diff_of_means=x.mean() - ref.mean(),
                          cliffs_delta=cliffs(x, ref), p_mannwhitney=stats.mannwhitneyu(x, ref).pvalue,
                          # per-side (Up / Down) ratios: the two sheets of the same dish
                          **{f'ratio_{s}': (df[(df.condition == cond) & (df.side == s)][col].mean() / df[(df.condition == 'woTHz') & (df.side == s)][col].mean()) for s in ['Up', 'Down']}))

def box3(ax, df, col, title, ylabel, unit, group, block, metric=None, ylim=None, log=False, hline=None):
    metric = metric or col
    for j, cond in enumerate(CONDS):
        g = df[df.condition == cond]; v = g[col].dropna().values
        if not len(v): continue
        rng = np.random.default_rng(j)
        for s in ['Up', 'Down']:
            vv = g[g.side == s][col].dropna().values
            ax.scatter(j + rng.uniform(-0.28, 0.28, len(vv)), vv, s=9, marker=SMARK[s], color=COL[cond], alpha=0.45, linewidths=0, zorder=3)
        ax.boxplot(v, positions=[j], widths=0.7, showfliers=False, whis=(5, 95), zorder=4, medianprops=dict(color='#0b0b0b', lw=1.8), boxprops=dict(color='#0b0b0b', lw=1.0), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
        ax.scatter([j], [v.mean()], marker='_', s=500, color='#c0392b', lw=2, zorder=5)
        ax.text(j, 0.01, f'n={len(v)}', ha='center', va='bottom', fontsize=8, color='#52514e', transform=ax.get_xaxis_transform())
    test(block, group, metric, df, col, unit, log)
    ref = df[df.condition == 'woTHz'][col].dropna()
    txt = []
    for cond in ['withTHz', 'Jasp']:
        x = df[df.condition == cond][col].dropna()
        if len(x) < 3 or len(ref) < 3: continue
        p = stats.mannwhitneyu(x, ref).pvalue; d = cliffs(x, ref)
        if unit == 'ratio': txt.append(f'{LABEL[cond]}: ×{x.mean() / ref.mean():.2f}, p={p:.2g}, δ={d:+.2f}')
        else: txt.append(f'{LABEL[cond]}: {x.mean() - ref.mean():+.3g}, p={p:.2g}, δ={d:+.2f}')
    ax.text(0.98, 0.98, '\n'.join(txt), transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
    ax.set_xticks(range(3)); ax.set_xticklabels([LABEL[c] for c in CONDS]); ax.set_xlim(-0.7, 2.7); ax.grid(axis='x', visible=False)
    if ylim: ax.set_ylim(*ylim)
    if log: ax.set_yscale('log')
    if hline is not None: ax.axhline(hline, color='#0b0b0b', lw=0.7, ls='--')
    ax.set_title(title, fontsize=9.5, loc='left'); ax.set_ylabel(ylabel, fontsize=8.5)

# ---------------------------------------------------------------- load
cm = pd.read_csv(f'{P}/cell_measurements.csv'); cm = cm[~cm.touches_border].copy(); cm['group'] = np.where(cm.leading_edge, 'edge', 'follower')
fb = pd.read_csv(f'{F}/fibre_measurements.csv'); fb = fb[~fb.touches_border].copy(); fb['group'] = np.where(fb.leading_edge, 'edge', 'follower')
br = pd.read_csv(f'{B20}/branch_cells.csv'); br = br[~br.touches_border].copy(); br['group'] = np.where(br.leading_edge, 'edge', 'follower')
fi = pd.read_csv(f'{X60}/filopodia_analysis/filopodia_per_50um_bin.csv')
b60 = pd.read_csv(f'{X60}/branch_analysis/branch_bins60.csv')
e20 = pd.read_csv(f'{E20}/edge_profile20_cells.csv'); e20 = e20[~e20.touches_border].copy()
eo = pd.read_csv(f'{E20}/edge_order_cells.csv')
e60 = pd.read_csv(f'{E60}/edge_profile60_bins.csv')
for d in [cm, fb, br, fi, b60, e20, eo, e60]: d['condition'] = pd.Categorical(d.condition, CONDS)
cm.to_csv(os.path.join(out, 'jasp_cells.csv'), index=False, float_format='%.6g')

# ---------------------------------------------------------------- fig18: overview (cells)
fig, axes = plt.subplots(4, 4, figsize=(18, 17))
for r, (grp, glab) in enumerate([('edge', '先端細胞'), ('follower', '後続細胞')]):
    g = cm[cm.group == grp]; gf = fb[fb.group == grp]; gb = br[br.group == grp]
    box3(axes[r, 0], g, 'actin_mean', f'{glab}: F-actin 平均強度 / 細胞', '背景差引き生カウント (生タイル)', 'ratio', grp, 'intensity', ylim=(0, None))
    box3(axes[r, 1], g, 'actin_total', f'{glab}: F-actin 積算量 / 細胞', 'カウント × px', 'ratio', grp, 'intensity', ylim=(0, None))
    box3(axes[r, 2], g, 'area_um2', f'{glab}: 細胞面積', 'µm²', 'ratio', grp, 'morphology', ylim=(0, None))
    box3(axes[r, 3], g, 'nuc_hoechst_mean', f'{glab}: Hoechst 核内平均', '背景差引き生カウント', 'ratio', grp, 'intensity', ylim=(0, None))
g = cm[cm.group == 'edge']
box3(axes[2, 0], g, 'actin_front_rear_ratio', '先端細胞: F-actin 前方/後方 比', '比 (対数)', 'ratio', 'edge', 'polarity', log=True, hline=1)
box3(axes[2, 1], g, 'offset_along_norm', '先端細胞: 核→重心オフセット (移動軸方向, 規格化)', '', 'diff', 'edge', 'polarity', hline=0)
gf = fb[fb.group == 'edge']
box3(axes[2, 2], gf, 'fibre_order', '先端細胞: 線維の配向秩序', '|⟨e^{2iθ}⟩| (1 = 全て平行)', 'diff', 'edge', 'fibres', ylim=(0, 1))
box3(axes[2, 3], gf, 'fibre_align_migration', '先端細胞: 線維の移動軸配向 ⟨cos 2θ⟩', '+1 平行 / −1 垂直', 'diff', 'edge', 'fibres', ylim=(-1, 1), hline=0)
gf = fb[fb.group == 'follower']
box3(axes[3, 0], gf, 'coherency_mean', '後続細胞: 構造テンソル coherency', '(λ1−λ2)/(λ1+λ2)', 'diff', 'follower', 'fibres', ylim=(0, 1))
box3(axes[3, 1], gf, 'fibre_order', '後続細胞: 線維の配向秩序', '|⟨e^{2iθ}⟩|', 'diff', 'follower', 'fibres', ylim=(0, 1))
box3(axes[3, 2], gf, 'fibre_length_per_area', '後続細胞: 線維骨格長 / 面積', 'µm / µm²', 'ratio', 'follower', 'fibres', ylim=(0, None))
gb = br[br.group == 'edge']
box3(axes[3, 3], gb, 'segment_len_mean_um', '先端細胞: 分岐間セグメント長 (20x)', 'µm', 'ratio', 'edge', 'junctions', ylim=(0, None))
# extra tests not plotted here
for grp in ['edge', 'follower']:
    gf = fb[fb.group == grp]; gb = br[br.group == grp]; g = cm[cm.group == grp]
    test('fibres', grp, 'coherency_mean', gf, 'coherency_mean', 'diff'); test('fibres', grp, 'fibre_align_migration', gf, 'fibre_align_migration', 'diff')
    test('fibres', grp, 'fibre_order', gf, 'fibre_order', 'diff'); test('fibres', grp, 'fibre_length_per_area', gf, 'fibre_length_per_area', 'ratio')
    test('fibres', grp, 'puncta_per_100um2', gf, 'puncta_per_100um2', 'ratio'); test('fibres', grp, 'fibre_area_frac', gf, 'fibre_area_frac', 'ratio')
    test('junctions', grp, 'junctions_per_100um', gb, 'junctions_per_100um', 'ratio'); test('junctions', grp, 'segment_len_mean_um', gb, 'segment_len_mean_um', 'ratio'); test('junctions', grp, 'Y_fraction', gb, 'Y_fraction', 'diff')
    test('intensity', grp, 'actin_mean', g, 'actin_mean', 'ratio'); test('intensity', grp, 'actin_total', g, 'actin_total', 'ratio'); test('morphology', grp, 'area_um2', g, 'area_um2', 'ratio')
    test('intensity', grp, 'nuc_hoechst_mean', g, 'nuc_hoechst_mean', 'ratio'); test('polarity', grp, 'actin_front_rear_ratio', g, 'actin_front_rear_ratio', 'ratio'); test('polarity', grp, 'offset_along_norm', g, 'offset_along_norm', 'diff')
test('fibres', 'edge', 'protrusions_per_100um', fb[fb.group == 'edge'], 'protrusions_per_100um', 'ratio')
handles = [Line2D([], [], marker=SMARK[s], ls='', color='#52514e', label=f'{s} シート') for s in ['Up', 'Down']] + [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in CONDS] + [Line2D([], [], marker='_', ls='', color='#c0392b', ms=14, mew=2, label='平均')]
fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
fig.suptitle('Fig. 18  20261022: Cont / THz / Jasplakinolide 10 nM (非照射) の 3 条件比較 — 細胞 1 個 = 1 点 (△ Up, ▽ Down), 箱 = 四分位/中央値, ひげ = 5–95%, 赤線 = 平均。'
             '×/差 = 平均の比または差 (vs Cont), p = Mann–Whitney, δ = Cliff\'s delta。各条件 1 皿 (Up/Down は同じ皿の両側のシート)', x=0.01, ha='left', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(os.path.join(out, 'fig18_jasp_overview.png'), dpi=120); plt.close(fig)

# ---------------------------------------------------------------- fig18b: distribution shape (quantile ratio) + filopodia + junctions 60x
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for r, (grp, glab) in enumerate([('edge', '先端細胞'), ('follower', '後続細胞')]):
    ax = axes[r, 0]
    g = cm[cm.group == grp]; x = g[g.condition == 'woTHz'].actin_mean.values
    ox = np.percentile(x, Q)
    for cond in ['withTHz', 'Jasp']:
        y = g[g.condition == cond].actin_mean.values; oy = np.percentile(y, Q)
        bx = np.array([np.percentile(RNG.choice(x, len(x)), Q) for _ in range(NB)]); by = np.array([np.percentile(RNG.choice(y, len(y)), Q) for _ in range(NB)])
        lo, hi = np.percentile(by / bx, [2.5, 97.5], axis=0)
        slope = np.polyfit(np.log(ox), np.log(oy), 1)[0]; bs = np.array([np.polyfit(np.log(a), np.log(b), 1)[0] for a, b in zip(bx, by)]); sci = np.percentile(bs, [2.5, 97.5])
        ax.plot(ox, oy / ox, '-o', color=COL[cond], ms=4, lw=1.5, label=f'{LABEL[cond]} / Cont: log-QQ 傾き {slope:.2f} [{sci[0]:.2f}, {sci[1]:.2f}]'); ax.fill_between(ox, lo, hi, color=COL[cond], alpha=0.15, lw=0)
        tests.append(dict(block='intensity', group=grp, metric='actin_mean_logQQ_slope', unit='slope', comparison=f'{LABEL[cond]} vs Cont', n_Cont=len(x), n_cond=len(y), mean_ratio=slope, ratio_ci_lo=sci[0], ratio_ci_hi=sci[1]))
    ax.axhline(1, color='#0b0b0b', lw=0.8); ax.set_xscale('log'); ax.set_xlabel('Cont の分位点 (F-actin 平均強度, 対数)'); ax.set_ylabel('条件の分位点 / Cont の分位点')
    ax.set_title(f'{glab}: 元の量に対する増加率 (分位点対応)', fontsize=9.5, loc='left'); ax.legend(fontsize=8, frameon=False)
# filopodia 60x
ax = axes[0, 1]
box3(ax, fi, 'per_100um', '60x: フィロポディア密度 (50 µm 区間ごと)', '先端数 / 100 µm', 'ratio', 'edge', 'filopodia', metric='filopodia_per_100um', ylim=(0, None))
ax = axes[1, 1]
box3(ax, fi, 'len_med_um', '60x: フィロポディア長 (区間中央値)', 'µm', 'ratio', 'edge', 'filopodia', metric='filopodia_len_med_um', ylim=(0, None))
# junctions 60x, 0-20 um band
ax = axes[0, 2]
bb = b60[b60.band.astype(str).str.startswith('0')] if 'band' in b60 else b60
box3(ax, bb, 'junctions_per_100um', f'60x: 分岐点 / 骨格 100 µm (縁から {str(bb.band.iloc[0]).replace("um", "") if len(bb) else "?"} µm 帯, 50 µm 区間)', '個 / 100 µm', 'ratio', 'edge', 'junctions', metric='junctions60_per_100um', ylim=(0, None))
ax = axes[1, 2]
box3(ax, bb, 'skeleton_per_area', '60x: 線維骨格長 / シート面積 (同じ帯)', 'µm / µm²', 'ratio', 'edge', 'junctions', metric='skeleton60_per_area', ylim=(0, None))
fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
fig.suptitle('Fig. 18b  20261022: 強度分布の形 (左) と 60x 指標 (フィロポディア、分岐点)。60x は細胞マスクなし (縁に沿った 50 µm 区間 = 1 点)', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(os.path.join(out, 'fig18b_jasp_qq_60x.png'), dpi=120); plt.close(fig)

# ---------------------------------------------------------------- fig18c: edge-distance profile (20x cells, 60x bins)
def zones(df, unit_cols):
    df = df.copy(); df['zone'] = pd.cut(df.band_lo, [-5, 1.99, 9.99, 100], labels=['縁 0–2 µm', 'ラメラ 2–10 µm', '内部 10–30 µm'])
    g = df.groupby(unit_cols + ['zone'], observed=True).agg(area=('area_um2', 'sum'), actin=('actin_mean', lambda v: np.average(v, weights=df.loc[v.index, 'area_um2'])), skel=('skeleton_um', 'sum'), par=('par_um', 'sum'), cos2d=('cos2d_mean', lambda v: np.average(v, weights=np.maximum(df.loc[v.index, 'n_skel_px'], 1)))).reset_index()
    g['par_density'] = g.par / g.area; g['skel_density'] = g.skel / g.area
    return g
z20 = zones(e20, ['image', 'condition', 'side', 'label']); z60 = zones(e60, ['image', 'condition', 'side', 'bin'])
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for r, (z, tag, bands) in enumerate([(z20, '20x 先端細胞', e20), (z60, '60x 50 µm 区間', e60)]):
    # profile of mean intensity vs distance
    ax = axes[r, 0]
    prof = bands.groupby(['condition', 'band_lo', 'band_hi'], observed=True).agg(m=('actin_mean', 'mean'), s=('actin_mean', 'sem')).reset_index(); prof['bc'] = (prof.band_lo + prof.band_hi) / 2
    for cond in CONDS:
        p = prof[prof.condition == cond]; ax.errorbar(p.bc, p.m, yerr=p.s, color=COL[cond], lw=1.3, marker='o', ms=3, capsize=0, label=LABEL[cond])
    ax.set_xscale('symlog', linthresh=2); ax.set_xlabel('自由端からの距離 (µm)'); ax.set_ylabel('F-actin 平均 (背景差引き)'); ax.set_title(f'{tag}: 距離プロファイル', fontsize=9.5, loc='left'); ax.legend(fontsize=8, frameon=False)
    ax = axes[r, 1]
    ref = prof[prof.condition == 'woTHz'].set_index('band_lo').m
    for cond in ['withTHz', 'Jasp']:
        p = prof[prof.condition == cond].set_index('band_lo'); ax.plot(p.bc, p.m / ref.reindex(p.index).values, '-o', color=COL[cond], ms=3.5, lw=1.5, label=f'{LABEL[cond]} / Cont')
    ax.axhline(1, color='#0b0b0b', lw=0.8); ax.set_xscale('symlog', linthresh=2); ax.set_xlabel('自由端からの距離 (µm)'); ax.set_ylabel('強度比 (vs Cont)'); ax.set_title(f'{tag}: 強度比', fontsize=9.5, loc='left'); ax.legend(fontsize=8, frameon=False)
    for k, (col, lab, unit) in enumerate([('par_density', '縁に平行な線維密度 (Δ<30°, µm/µm²)', 'ratio'), ('cos2d', '向き ⟨cos 2Δ⟩ (1 = 縁に平行)', 'diff')]):
        ax = axes[r, 2 + k]
        for jz, zn in enumerate(['縁 0–2 µm', 'ラメラ 2–10 µm', '内部 10–30 µm']):
            zz = z[z.zone == zn]
            for j, cond in enumerate(CONDS):
                v = zz[zz.condition == cond][col].dropna().values
                if not len(v): continue
                x0 = jz * 4 + j
                ax.boxplot(v, positions=[x0], widths=0.7, showfliers=False, whis=(5, 95), medianprops=dict(color='#0b0b0b', lw=1.5), boxprops=dict(color=COL[cond], lw=1.2), whiskerprops=dict(color=COL[cond]), capprops=dict(color=COL[cond]))
                ax.scatter([x0], [v.mean()], marker='_', s=300, color='#c0392b', lw=2, zorder=5)
            ref = zz[zz.condition == 'woTHz'][col].dropna()
            for j, cond in enumerate(['withTHz', 'Jasp']):
                x = zz[zz.condition == cond][col].dropna()
                if len(x) < 3 or len(ref) < 3: continue
                lo, hi = boot_ratio(x, ref); p = stats.mannwhitneyu(x, ref).pvalue
                tests.append(dict(block=f'edge_profile_{tag[:3]}', group=zn, metric=col, unit=unit, comparison=f'{LABEL[cond]} vs Cont', n_Cont=len(ref), n_cond=len(x), mean_Cont=ref.mean(), mean_cond=x.mean(),
                                  mean_ratio=x.mean() / ref.mean() if unit == 'ratio' else np.nan, ratio_ci_lo=lo if unit == 'ratio' else np.nan, ratio_ci_hi=hi if unit == 'ratio' else np.nan, diff_of_means=x.mean() - ref.mean(), cliffs_delta=cliffs(x, ref), p_mannwhitney=p))
                ax.text(jz * 4 + 1, 0.975 - 0.065 * j, (f'{LABEL[cond]} ×{x.mean()/ref.mean():.2f} p={p:.2g}' if unit == 'ratio' else f'{LABEL[cond]} {x.mean()-ref.mean():+.2f} p={p:.2g}'), transform=ax.get_xaxis_transform(), ha='center', fontsize=7, color=COL[cond])
            # zone intensity ratio tests
            ref_i = zz[zz.condition == 'woTHz'].actin.dropna()
            for cond in ['withTHz', 'Jasp']:
                x = zz[zz.condition == cond].actin.dropna()
                if len(x) < 3 or len(ref_i) < 3 or k: continue
                lo, hi = boot_ratio(x, ref_i)
                tests.append(dict(block=f'edge_profile_{tag[:3]}', group=zn, metric='actin_mean_zone', unit='ratio', comparison=f'{LABEL[cond]} vs Cont', n_Cont=len(ref_i), n_cond=len(x), mean_Cont=ref_i.mean(), mean_cond=x.mean(), mean_ratio=x.mean() / ref_i.mean(), ratio_ci_lo=lo, ratio_ci_hi=hi, cliffs_delta=cliffs(x, ref_i), p_mannwhitney=stats.mannwhitneyu(x, ref_i).pvalue))
        ax.set_xticks([1, 5, 9]); ax.set_xticklabels(['縁 0–2', 'ラメラ 2–10', '内部 10–30 µm']); ax.set_title(f'{tag}: {lab}', fontsize=9.5, loc='left'); ax.grid(axis='x', visible=False); ax.set_ylim(top=ax.get_ylim()[1] + 0.3 * (ax.get_ylim()[1] - ax.get_ylim()[0]))
fig.legend(handles=[Line2D([], [], color=COL[c], lw=2, label=LABEL[c]) for c in CONDS], loc='upper right', ncol=3, frameon=False, fontsize=9)
fig.suptitle('Fig. 18c  20261022: 自由端からの距離別 F-actin (上 20x 先端細胞, 下 60x)。箱 = 四分位/中央値 (色 = 条件), 赤線 = 平均, p = Mann–Whitney vs Cont', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(os.path.join(out, 'fig18c_jasp_edge_profile.png'), dpi=120); plt.close(fig)

# fig8-style alignment split (edge order) for the 3 conditions
for col, lab in [('align_all', 'cos2θ 全体'), ('align_margin', 'cos2θ 縁 0–3 µm'), ('align_inner', 'cos2θ 内部 >3 µm'), ('frac_w_margin', '骨格の縁 0–3 µm 割合 (重み付き)')]:
    test('edge_order', 'edge', col, eo, col, 'diff')

T = pd.DataFrame(tests); T = T.drop_duplicates(subset=['block', 'group', 'metric', 'comparison'])
T.to_csv(os.path.join(out, 'jasp_tests.csv'), index=False, float_format='%.4g')
pd.set_option('display.width', 300); pd.set_option('display.max_rows', 500)
print(T[['block', 'group', 'metric', 'comparison', 'n_Cont', 'n_cond', 'mean_Cont', 'mean_cond', 'mean_ratio', 'ratio_ci_lo', 'ratio_ci_hi', 'diff_of_means', 'cliffs_delta', 'p_mannwhitney', 'ratio_Up', 'ratio_Down']].round(3).to_string())
