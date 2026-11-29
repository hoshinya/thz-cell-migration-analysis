"""
Filopodia density, THz ON vs OFF, all available data merged.
  60x (2026-09-14 only; Up + Down montages pooled per condition): unit = 50-um bin of the free edge (tips / 100 um), and per filopodium length.
  20x proxy (both experiments): 'protrusions per 100 um of free edge' per leading-edge cell from wh_fibers.py (ridges >= 1 um reaching
  the cell outline within 6 um; 0.275 um/px so only the larger protrusions are resolved) - low-resolution cross-check only.
Usage: python wh_filo_merge.py <out_dir>
"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LABEL = {'woTHz': 'THz なし', 'withTHz': 'THz あり'}; SMARK = {'Up': '^', 'Down': 'v'}; EMARK = {'20260910': 'o', '20260914': 's', '20260919': '^', '20261022': 'D'}
RNG = np.random.default_rng(0)
out = sys.argv[1]
SRC60 = {'20260914': 'wh2/x60_raw/filopodia_analysis', '20260919': 'wh3/x60_raw/filopodia_analysis', '20261022': 'wh6f/x60_raw/filopodia_analysis'}   # gain-free raw-tile 60x mosaics
Bs, Fs = [], []
for e, d in SRC60.items():
    b = pd.read_csv(os.path.join(d, 'filopodia_per_50um_bin.csv')); f = pd.read_csv(os.path.join(d, 'filopodia.csv')); b['experiment'] = e; f['experiment'] = e; Bs.append(b); Fs.append(f)
B = pd.concat(Bs, ignore_index=True); F = pd.concat(Fs, ignore_index=True)
B['tips_per_component'] = B.n_tips / B.n_components.replace(0, np.nan)
prox = []
for exp, d in [('20260910', 'wh/raw_stacks/fibre_analysis'), ('20260914', 'wh2/stacks/fibre_analysis'), ('20260919', 'wh3/stacks/fibre_analysis'), ('20261022', 'wh6f/stacks/fibre_analysis')]:
    fb = pd.read_csv(f'{d}/fibre_measurements.csv'); e = fb[fb.leading_edge & ~fb.touches_border & fb.protrusions_per_100um.notna()].copy(); e['experiment'] = exp; prox.append(e)
P = pd.concat(prox, ignore_index=True)
B.to_csv(os.path.join(out, 'filopodia_bins_merged.csv'), index=False, float_format='%.5g'); F.to_csv(os.path.join(out, 'filopodia_merged.csv'), index=False, float_format='%.5g')
P[['experiment', 'image', 'condition', 'side', 'label', 'free_edge_len_um', 'protrusions_per_100um', 'protrusion_len_med_um']].to_csv(os.path.join(out, 'protrusions20x_edge_cells_merged.csv'), index=False, float_format='%.5g')

def cliffs(x, y):
    x, y = np.asarray(x), np.asarray(y); return float(np.sign(x[:, None] - y[None, :]).mean())

def boot_diff(x, y, stat=np.mean, n=5000):
    d = np.array([stat(RNG.choice(y, len(y))) - stat(RNG.choice(x, len(x))) for _ in range(n)]); return np.percentile(d, [2.5, 97.5])

def box(ax, v, pos, cond, marks=None, rng=None):
    if marks is None: ax.scatter(pos + rng.uniform(-0.28, 0.28, len(v)), v, s=10, color=COL[cond], alpha=0.55, linewidths=0, zorder=3)
    else:
        for mk, sel in marks: ax.scatter(pos + rng.uniform(-0.28, 0.28, sel.sum()), v[sel], s=16, marker=mk, color=COL[cond], alpha=0.6, linewidths=0, zorder=3)
    ax.boxplot(v, positions=[pos], widths=0.6, showfliers=False, whis=(5, 95), zorder=4, medianprops=dict(color='#0b0b0b', lw=1.8), boxprops=dict(color='#0b0b0b', lw=1.0), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
    ax.scatter([pos], [np.mean(v)], marker='_', s=420, color='#c0392b', lw=2, zorder=5)

rows = []
fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
# --- A: tips / 100 um per 50-um bin (60x, pooled Up+Down)
ax = axes[0, 0]
for j, cond in enumerate(['woTHz', 'withTHz']):
    g = B[B.condition == cond]; v = g.per_100um.values
    box(ax, v, j, cond, [(EMARK[e], (g.experiment == e).values) for e in SRC60], np.random.default_rng(j))
    ax.text(j, 0.3, f'n={len(v)} 区間\n平均 {v.mean():.2f}\n中央値 {np.median(v):.2f}', ha='center', va='bottom', fontsize=8, color='#52514e')
x = B[B.condition == 'woTHz'].per_100um.values; y = B[B.condition == 'withTHz'].per_100um.values
ci = boot_diff(x, y); p_mw = stats.mannwhitneyu(y, x).pvalue; p_t = stats.ttest_ind(y, x, equal_var=False).pvalue
rows.append(dict(data='60x bins', metric='tips_per_100um', n_OFF=len(x), n_ON=len(y), mean_OFF=x.mean(), mean_ON=y.mean(), diff_ON_minus_OFF=y.mean() - x.mean(), diff_ci_lo=ci[0], diff_ci_hi=ci[1], ratio=y.mean() / x.mean(), median_OFF=np.median(x), median_ON=np.median(y), p_mw=p_mw, p_welch=p_t, cliffs_delta=cliffs(y, x)))
ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL['woTHz'], LABEL['withTHz']]); ax.set_xlim(-0.7, 1.7); ax.set_ylim(0, 20); ax.grid(axis='x', visible=False)
ax.set_ylabel('先端数 / 100 µm (50 µm 区間ごと)'); ax.set_title('60x: フィロポディア密度 (3 実験 × Up/Down をマージ; □ 0914, △ 0919, ◇ 1022)', fontsize=9.5, loc='left')
ax.text(0.98, 0.98, f'差 (あり−なし) = {y.mean()-x.mean():+.2f} /100 µm [{ci[0]:+.2f}, {ci[1]:+.2f}]\nMW p={p_mw:.2g}, Welch t p={p_t:.2g}, δ={cliffs(y, x):+.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=8, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
# --- B: per image (4 montages) + per side
ax = axes[0, 1]
img = B.groupby(['experiment', 'image', 'condition', 'side']).agg(edge_um=('edge_len_um', 'sum'), tips=('n_tips', 'sum'), comps=('n_components', 'sum')).reset_index(); img['per_100um'] = img.tips / img.edge_um * 100
for j, cond in enumerate(['woTHz', 'withTHz']):
    g = img[img.condition == cond]
    g = g.sort_values('per_100um', ascending=False)
    for k, (_, r) in enumerate(g.iterrows()):
        ax.scatter(j + (k - 1.5) * 0.12, r.per_100um, marker=EMARK[r.experiment], s=80, color=COL[cond], edgecolors='white', linewidths=0.8, zorder=3)
        ax.text(j + 0.3, 13.5 - k * 0.7 - (0 if j == 0 else 4.5), f'{r.experiment[-4:]} {r.side}: {r.per_100um:.1f}', fontsize=7.5, va='center', color='#52514e')
    ax.hlines(g.per_100um.mean(), j - 0.25, j + 0.25, color='#c0392b', lw=2, zorder=2)
x = img[img.condition == 'woTHz'].per_100um; y = img[img.condition == 'withTHz'].per_100um
p_img = stats.mannwhitneyu(y, x).pvalue if len(x) > 1 and len(y) > 1 else np.nan
ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL['woTHz'], LABEL['withTHz']]); ax.set_xlim(-0.6, 1.9); ax.set_ylim(0, 16); ax.grid(axis='x', visible=False)
ax.set_ylabel('先端数 / 100 µm (画像全体)'); ax.set_title(f'60x: 画像 (モンタージュ) 単位, 条件あたり {len(x)} 枚 (MW p={p_img:.2g})', fontsize=9.5, loc='left')
for _, r in img.iterrows(): rows.append(dict(data='60x image', metric='tips_per_100um', image=f'{r.experiment}_{r.image}', condition=r.condition, side=r.side, value=r.per_100um, n_tips=int(r.tips), edge_um=r.edge_um))
rows.append(dict(data='60x images', metric='tips_per_100um', n_OFF=len(x), n_ON=len(y), mean_OFF=x.mean(), mean_ON=y.mean(), ratio=y.mean() / x.mean(), p_mw=p_img))
# --- C: length per tip (per filopodium)
ax = axes[0, 2]
for j, cond in enumerate(['woTHz', 'withTHz']):
    g = F[F.condition == cond]; v = g.length_per_tip_um.values
    box(ax, v, j, cond, [(EMARK[e], (g.experiment == e).values) for e in SRC60], np.random.default_rng(j))
    ax.text(j, 0.52, f'n={len(v)}\n中央値 {np.median(v):.2f} µm', ha='center', va='bottom', fontsize=8, color='#52514e')
x = F[F.condition == 'woTHz'].length_per_tip_um.values; y = F[F.condition == 'withTHz'].length_per_tip_um.values
p_mw = stats.mannwhitneyu(y, x).pvalue
rows.append(dict(data='60x filopodia', metric='length_per_tip_um', n_OFF=len(x), n_ON=len(y), mean_OFF=x.mean(), mean_ON=y.mean(), median_OFF=np.median(x), median_ON=np.median(y), ratio=np.median(y) / np.median(x), p_mw=p_mw, cliffs_delta=cliffs(y, x)))
ax.set_yscale('log'); ax.set_ylim(0.5, 30); ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL['woTHz'], LABEL['withTHz']]); ax.set_xlim(-0.7, 1.7); ax.grid(axis='x', visible=False)
ax.set_ylabel('長さ / 先端 (µm, 対数軸)'); ax.set_title('60x: フィロポディア長 (1 点 = 1 本/クラスター)', fontsize=9.5, loc='left')
ax.text(0.98, 0.98, f'中央値 {np.median(x):.2f} vs {np.median(y):.2f} µm, MW p={p_mw:.2g}', transform=ax.transAxes, ha='right', va='top', fontsize=8, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
# --- D: components / 100 um and tips per component
ax = axes[1, 0]
for j, cond in enumerate(['woTHz', 'withTHz']):
    g = B[B.condition == cond]; v = g.components_per_100um.values
    box(ax, v, j, cond, [(EMARK[e], (g.experiment == e).values) for e in SRC60], np.random.default_rng(j))
    ax.text(j, 0.3, f'n={len(v)}\n平均 {v.mean():.2f}', ha='center', va='bottom', fontsize=8, color='#52514e')
x = B[B.condition == 'woTHz'].components_per_100um.values; y = B[B.condition == 'withTHz'].components_per_100um.values
ci = boot_diff(x, y); p_mw = stats.mannwhitneyu(y, x).pvalue
rows.append(dict(data='60x bins', metric='components_per_100um', n_OFF=len(x), n_ON=len(y), mean_OFF=x.mean(), mean_ON=y.mean(), diff_ON_minus_OFF=y.mean() - x.mean(), diff_ci_lo=ci[0], diff_ci_hi=ci[1], ratio=y.mean() / x.mean(), median_OFF=np.median(x), median_ON=np.median(y), p_mw=p_mw, cliffs_delta=cliffs(y, x)))
ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL['woTHz'], LABEL['withTHz']]); ax.set_xlim(-0.7, 1.7); ax.set_ylim(0, 18); ax.grid(axis='x', visible=False)
ax.set_ylabel('突起 (連結成分) 数 / 100 µm'); ax.set_title('60x: 突起の本数 (分岐クラスターを 1 と数える)', fontsize=9.5, loc='left')
ax.text(0.98, 0.98, f'差 = {y.mean()-x.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}], MW p={p_mw:.2g}', transform=ax.transAxes, ha='right', va='top', fontsize=8, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
# --- E: density along the edge, both conditions overlaid (position effect)
ax = axes[1, 1]
for cond in ['woTHz', 'withTHz']:
    for (e, side), ls in zip([(e, sd) for e in SRC60 for sd in ['Up', 'Down']], ['-', ':', '--', '-.', (0, (5, 1)), (0, (1, 1))]):
        g = B[(B.condition == cond) & (B.side == side) & (B.experiment == e)].sort_values('bin')
        ax.plot(g.bin * 50 + 25, g.per_100um, ls=ls, color=COL[cond], lw=1.1, alpha=0.85, label=f'{LABEL[cond]} {e[-4:]} {side}')
ax.set_xlabel('自由端に沿った位置 (µm)'); ax.set_ylabel('先端数 / 100 µm'); ax.legend(fontsize=8, frameon=False, ncol=2); ax.set_title('60x: 縁に沿ったプロファイル (生タイル モザイク)', fontsize=9.5, loc='left')
# --- F: 20x proxy, both experiments, edge cells
ax = axes[1, 2]
for j, cond in enumerate(['woTHz', 'withTHz']):
    g = P[P.condition == cond]; v = g.protrusions_per_100um.values
    box(ax, v, j, cond, [(EMARK[e], (g.experiment == e).values) for e in ['20260910', '20260914', '20260919', '20261022']], np.random.default_rng(j))
    ax.text(j, 0.1, f'n={len(v)} 細胞\n平均 {v.mean():.2f}', ha='center', va='bottom', fontsize=8, color='#52514e')
x = P[P.condition == 'woTHz'].protrusions_per_100um.values; y = P[P.condition == 'withTHz'].protrusions_per_100um.values
p_mw = stats.mannwhitneyu(y, x).pvalue; ci = boot_diff(x, y)
per = {}
for e in ['20260910', '20260914', '20260919', '20261022']:
    xe = P[(P.condition == 'woTHz') & (P.experiment == e)].protrusions_per_100um; ye = P[(P.condition == 'withTHz') & (P.experiment == e)].protrusions_per_100um
    per[e] = (xe.mean(), ye.mean(), stats.mannwhitneyu(ye, xe).pvalue)
    rows.append(dict(data=f'20x proxy {e}', metric='protrusions_per_100um', n_OFF=len(xe), n_ON=len(ye), mean_OFF=xe.mean(), mean_ON=ye.mean(), median_OFF=xe.median(), median_ON=ye.median(), p_mw=per[e][2]))
rows.append(dict(data='20x proxy merged', metric='protrusions_per_100um', n_OFF=len(x), n_ON=len(y), mean_OFF=x.mean(), mean_ON=y.mean(), diff_ON_minus_OFF=y.mean() - x.mean(), diff_ci_lo=ci[0], diff_ci_hi=ci[1], median_OFF=np.median(x), median_ON=np.median(y), p_mw=p_mw, cliffs_delta=cliffs(y, x)))
ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL['woTHz'], LABEL['withTHz']]); ax.set_xlim(-0.7, 1.7); ax.set_ylim(0, 10); ax.grid(axis='x', visible=False)
ax.set_ylabel('突起数 / 100 µm 自由端 (先端細胞ごと)'); ax.set_title('20x 参考: 先端細胞の自由端の突起 (≥1 µm)\n4 実験マージ (○ 0910, □ 0914, △ 0919, ◇ 1022)', fontsize=9.5, loc='left')
ax.text(0.98, 0.98, f'マージ: 平均 {x.mean():.2f} vs {y.mean():.2f}, MW p={p_mw:.2g}\n' + '\n'.join(f'{e}: {a:.2f} vs {b:.2f}, p={p:.2g}' for e, (a, b, p) in per.items()), transform=ax.transAxes, ha='right', va='top', fontsize=8, color='#52514e', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2), zorder=6)
handles = [Line2D([], [], marker=EMARK[e], ls='', color='#52514e', label=e) for e in ['20260910', '20260914', '20260919', '20261022']] + [Line2D([], [], marker='o', ls='', color=COL[c], label=LABEL[c]) for c in ['woTHz', 'withTHz']] + [Line2D([], [], marker='_', ls='', color='#c0392b', ms=14, mew=2, label='平均')]
fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=9)
fig.suptitle('フィロポディア密度: THz あり / なし の比較 (60x: 0914 + 0919 + 1022、ゲイン補正なしの生タイル モザイク、Up と Down をマージ; 箱 = 四分位/中央値, ひげ = 5–95%)', x=0.01, ha='left', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(os.path.join(out, 'fig15_filopodia_merged.png'), dpi=130)
T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'filopodia_merged_tests.csv'), index=False, float_format='%.4g'); pd.set_option('display.width', 250); print(T.round(3).to_string())
