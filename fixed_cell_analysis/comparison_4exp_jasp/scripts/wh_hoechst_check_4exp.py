"""Hoechst-channel check of imaging/staining equivalence between conditions (raw-tile stacks). Usage: python wh_hoechst_check.py <out_dir>"""
import pandas as pd, numpy as np, glob, sys, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LABEL = {'woTHz': 'THz なし', 'withTHz': 'THz あり'}
src = {'20260910': 'wh/raw_tiles_stacks/polarity_analysis_cellpose', '20260914': 'wh2/stacks_tiles/polarity_analysis_cellpose', '20260919': 'wh3/stacks_tiles/polarity_analysis_cellpose', '20261022': 'wh6f/stacks_tiles/polarity_analysis_cellpose'}
out = sys.argv[1]
X = pd.read_csv(os.path.join(out, 'channel_crosscheck_cells.csv')); X['exp'] = X.exp.astype(int).astype(str).str.zfill(4)
fig, axes = plt.subplots(len(src), 3, figsize=(14.5, 3.9 * len(src)))
summary = []
for r, (exp, d) in enumerate(src.items()):
    c = pd.read_csv(f'{d}/cell_measurements.csv'); c = c[~c.touches_border & (c.n_nuclei == 1)]
    tb = pd.concat([pd.read_csv(f) for f in glob.glob(f'{d}/*_tile_backgrounds.csv')]); tb = tb[tb.n_wound_px >= 2000]
    tb['condition'] = np.where(tb.image.str.startswith('withTHz'), 'withTHz', 'woTHz')
    ax = axes[r, 0]
    bins = np.linspace(0, np.percentile(c.nuc_hoechst_integrated / 1e6, 99.5), 70)
    for cond in ['woTHz', 'withTHz']:
        v = c[c.condition == cond].nuc_hoechst_integrated / 1e6
        ax.hist(v, bins=bins, histtype='stepfilled', alpha=0.35, color=COL[cond], label=f'{LABEL[cond]} (n={len(v)})', density=True)
    for k, cond in enumerate(['woTHz', 'withTHz']):
        g1 = c[c.condition == cond].g1_reference.median() / 1e6
        ax.axvline(g1, color=COL[cond], lw=1.5, ls='--'); ax.text(g1 + 0.3, ax.get_ylim()[1] * (0.97 - 0.1 * k), f'G1 = {g1:.1f}', color=COL[cond], fontsize=8, ha='left', va='top')
    ax.set_title(f'{exp}: 核 1 個あたりの Hoechst 積算強度 (単核細胞)', fontsize=9.5, loc='left'); ax.legend(fontsize=8, frameon=False); ax.set_xlabel('積算強度 (×10⁶ カウント, 背景差引き)'); ax.set_yticks([])
    ax = axes[r, 1]
    mets = [('nuc_hoechst_mean', 'Hoechst\n核内平均'), ('nuc_hoechst_integrated', 'Hoechst\n核積算'), ('g1_reference', 'Hoechst\nG1 ピーク'), ('actin_mean', 'F-actin\n細胞平均'), ('actin_total', 'F-actin\n細胞積算')]
    ratios = []
    for m, lab in mets:
        if m == 'g1_reference':
            x = c[c.condition == 'withTHz'].groupby('image')[m].first(); y = c[c.condition == 'woTHz'].groupby('image')[m].first()
            ratios.append(x.mean() / y.mean()); summary.append(dict(experiment=exp, metric=m, woTHz=y.mean(), withTHz=x.mean(), ratio=x.mean() / y.mean(), p=np.nan))
        else:
            x = c[c.condition == 'withTHz'][m]; y = c[c.condition == 'woTHz'][m]
            ratios.append(x.median() / y.median()); summary.append(dict(experiment=exp, metric=m, woTHz=y.median(), withTHz=x.median(), ratio=x.median() / y.median(), p=stats.mannwhitneyu(x, y).pvalue))
    xc = X[X.exp == exp[-4:]]
    for m, lab in [('ho_cyto', 'Hoechst\n細胞質'), ('ph_nuc', 'F-actin ch.\n核の位置')]:
        x = xc[xc.condition == 'withTHz'][m]; y = xc[xc.condition == 'woTHz'][m]
        ratios.append(x.median() / y.median()); mets.append((m, lab)); summary.append(dict(experiment=exp, metric=m, woTHz=y.median(), withTHz=x.median(), ratio=x.median() / y.median(), p=stats.mannwhitneyu(x, y).pvalue))
    for ch, lab in [('hoechst', 'Hoechst\n創傷背景'), ('actin', 'F-actin ch.\n創傷背景')]:
        x = tb[(tb.condition == 'withTHz') & (tb.channel == ch)].background; y = tb[(tb.condition == 'woTHz') & (tb.channel == ch)].background
        ratios.append(x.median() / y.median()); mets.append((ch, lab)); summary.append(dict(experiment=exp, metric=f'background_{ch}', woTHz=y.median(), withTHz=x.median(), ratio=x.median() / y.median(), p=np.nan))
    cols = ['#5b4fcf'] * 3 + ['#2a9d8f'] * 2 + ['#5b4fcf', '#2a9d8f', '#5b4fcf', '#2a9d8f']
    ax.bar(range(len(ratios)), ratios, color=cols, width=0.65)
    for i, v in enumerate(ratios): ax.text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=8)
    ax.axhline(1, color='#0b0b0b', lw=0.8, ls='--'); ax.set_xticks(range(len(ratios))); ax.set_xticklabels([l for _, l in mets], fontsize=7.5)
    ax.set_ylim(0, max(ratios) * 1.2); ax.set_title(f'{exp}: THz あり / なし の比 (紫 = Hoechst ch., 緑 = F-actin ch.)', fontsize=9.5, loc='left')
    ax = axes[r, 2]; ax.set_axis_off()
    t = c.groupby('image').agg(n=('label', 'size'), HO_nuc=('nuc_hoechst_mean', 'median'), G1=('g1_reference', 'first'), PH_cell=('actin_mean', 'median'), bgHO=('background_hoechst', 'first'), bgPH=('background_actin', 'first'))
    txt = f'{"image":14s}{"n":>5s}{"HO nuc":>8s}{"G1 e6":>7s}{"PH cell":>9s}{"bg HO":>7s}{"bg PH":>7s}\n'
    for img, rr in t.iterrows():
        txt += f'{img:14s}{int(rr.n):5d}{rr.HO_nuc:8.0f}{rr.G1/1e6:7.1f}{rr.PH_cell:9.0f}{rr.bgHO:7.0f}{rr.bgPH:7.0f}\n'
    ax.text(0, 0.95, txt, family='DejaVu Sans Mono', fontsize=8.5, va='top', transform=ax.transAxes)
    ax.set_title(f'{exp}: 画像ごとの中央値 (生カウント)\nHO nuc = 核内 Hoechst 平均, G1 = G1 ピーク (×10⁶), PH cell = 細胞内 F-actin 平均, bg = 創傷背景', fontsize=8.5, loc='left')
fig.suptitle('Hoechst チャネルによる撮像・染色条件の検証 (ゲイン補正なしの生タイル、背景 = タイルごとの創傷中央値)', x=0.01, ha='left', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(out, 'fig11_hoechst_check.png'), dpi=130)
S = pd.DataFrame(summary); S.to_csv(os.path.join(out, 'hoechst_check.csv'), index=False, float_format='%.4g'); print(S.round(3).to_string())
