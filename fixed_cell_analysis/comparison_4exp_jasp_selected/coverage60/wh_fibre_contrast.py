"""Fibre contrast: how much of the phalloidin signal is organised as oriented lines.
Per window: C = mean over the window of (max_theta R_theta - min_theta R_theta) / mean intensity of the window, where R_theta are the
non-negative line-filter responses (18 directions). min_theta R is the isotropic (blob/flat) part, so the numerator is the anisotropic
line energy. C is invariant to a global intensity scaling but increases with signal-to-noise ratio, so THz-control comparisons are made
(i) as measured, (ii) at matched absolute window intensity (same SNR) and (iii) after degrading the THz crops to the control SNR.
60x: the 189 leading-edge cells fully inside the 60x field (same crops as wh_agree60). 20x: all selected cells (edge + follower).
Usage: python wh7/wh_fibre_contrast.py <out>"""
import os, sys, json, numpy as np, pandas as pd, tifffile, cv2, warnings
from scipy import ndimage as ndi
from scipy.stats import pearsonr, spearmanr
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, 'wh7'); from wh_orient_bank import responses; from wh_cortex_contrast20 import SETS, SEL
warnings.filterwarnings('ignore'); out = sys.argv[1]; os.makedirs(out, exist_ok=True)
NA = 18; PX20 = 0.275
REG = json.load(open('cmp4sel_cov_pw2/registration.json')); COV = pd.read_csv('cmp4sel_cov_pw2/coverage_cells.csv', dtype={'experiment': str})
NOISE_A, NOISE_G = 220.0, 0.5          # pixel-noise model var = A + mean/G (counts), from the 0914 control 60x mosaic (wh_bank60_noise)
rng = np.random.default_rng(0)

def window_table(img, mask, sa, sl, win):
    st, _ = responses(img.astype(np.float32), sa, sl, NA); iso = st.min(axis=0); ani = st.max(axis=0) - iso; del st
    H, W = mask.shape; rows = []
    for y in range(0, H - win + 1, win):
        for x in range(0, W - win + 1, win):
            m = mask[y:y + win, x:x + win]
            if m.mean() < 0.8: continue
            I = img[y:y + win, x:x + win][m].mean()
            if I <= 0: continue
            rows.append((I, ani[y:y + win, x:x + win][m].mean() / I, iso[y:y + win, x:x + win][m].mean() / I))
    return np.array(rows) if rows else np.zeros((0, 3))

def degrade(img, f):
    """add Gaussian noise so that SNR drops by factor f (variance x f^2) under the model var = A + mean/G"""
    v0 = NOISE_A + np.clip(img, 0, None) / NOISE_G; return np.clip(img + rng.standard_normal(img.shape).astype(np.float32) * np.sqrt(v0 * (f ** 2 - 1)), 0, None)

cell_rows, win_rows = [], []
for exp, img, src, tidf, mstem, pdir, srcname in ([] if '--stats' in sys.argv else SETS):
    cm = pd.read_csv(f'{pdir}/cell_measurements.csv'); cm = cm[cm.source_file == srcname]; cname = cm.image.iloc[0]
    cell = tifffile.imread(mstem + '_cp_cells.tif').astype(np.int32); nuc = tifffile.imread(mstem + '_cp_nuclei.tif').astype(np.int32)
    if src[0] == 'stack': a = tifffile.imread(src[1]); PH = a[1].astype(np.float32); del a
    else: PH = tifffile.imread(src[2]).astype(np.float32)
    tid = tifffile.imread(tidf); tidP = tid[1] if tid.ndim == 3 else tid
    H = min(PH.shape[0], cell.shape[0]); W = min(PH.shape[1], cell.shape[1]); PH, cell, nuc, tidP = PH[:H, :W], cell[:H, :W], nuc[:H, :W], tidP[:H, :W]
    tb = pd.read_csv(f'{pdir}/{cname}_tile_backgrounds.csv'); tb = tb[tb.channel == 'actin']; bg20 = np.full((H, W), cm.background_actin.iloc[0], np.float32)
    for _, rr in tb.iterrows(): bg20[tidP == rr.tile] = rr.background
    A20 = np.clip(PH - bg20, 0, None); del PH, bg20, tidP
    # ---- 20x: all selected cells
    st, _ = responses(A20, 1.0, 3.0, NA); iso20 = st.min(axis=0); ani20 = st.max(axis=0) - iso20; del st
    sel = SEL[(SEL.experiment == exp) & (SEL.image == cname)]; objs = ndi.find_objects(cell)
    for _, s in sel.iterrows():
        lab = int(s.label); sl = objs[lab - 1]
        if sl is None: continue
        m = (cell[sl] == lab) & ~ndi.binary_dilation(nuc[sl] == lab, iterations=2); a = A20[sl]; rows = []
        for y in range(0, m.shape[0] - 11, 12):
            for x in range(0, m.shape[1] - 11, 12):
                mm = m[y:y + 12, x:x + 12]
                if mm.mean() < 0.8: continue
                I = a[y:y + 12, x:x + 12][mm].mean()
                if I <= 0: continue
                rows.append((I, ani20[sl][y:y + 12, x:x + 12][mm].mean() / I, iso20[sl][y:y + 12, x:x + 12][mm].mean() / I))
        if len(rows) < 5: continue
        r = np.array(rows); cell_rows.append(dict(experiment=exp, image=cname, condition=s.condition, side=s.side, group=s.group, label=lab, mag='20x', n_win=len(r), I_mean=float(r[:, 0].mean()), C=float(r[:, 1].mean()), C_iso=float(r[:, 2].mean())))
    del ani20, iso20
    # ---- 60x: fully covered edge cells
    key = f'{exp}_{img}'
    if key in REG:
        chunks = [c for c in REG[key]['chunks'] if c.get('consensus')]
        cells_ok = COV[(COV.experiment == exp) & (COV.image == cname) & (COV.group == 'edge') & (COV.fully_covered)]
        A60 = tifffile.imread(REG[key]['mosaic']).astype(np.float32); H60, W60 = A60.shape
        far = ndi.distance_transform_edt(cell == 0) > 40; samples = []
        ys, xs = np.nonzero(far[::8, ::8])
        for i in rng.permutation(len(ys))[:600]:
            Y, X = ys[i] * 8, xs[i] * 8; c = next((c for c in chunks if c['x0'] <= X < c['x0'] + c['w'] and c['y0'] <= Y < c['y0'] + c['h']), None)
            if c is None: continue
            x60 = int(c['x_start'] + (X - c['x0']) * c['scale']); y60 = int((Y - c['y0']) * c['scale'])
            if 50 <= y60 < H60 - 50 and 50 <= x60 < W60 - 50:
                P = A60[y60 - 50:y60 + 50, x60 - 50:x60 + 50]
                if (P > 0).all(): samples.append(np.median(P))
            if len(samples) >= 40: break
        bg = float(np.median(samples)) if samples else float(np.percentile(A60[A60 > 0], 5))
        for _, r in cells_ok.iterrows():
            lab = int(r.label); sl = objs[lab - 1]; m20 = (cell[sl] == lab) & ~ndi.binary_dilation(nuc[sl] == lab, iterations=2)
            cy, cx = ndi.center_of_mass(cell[sl] == lab); X = sl[1].start + cx; c = next((c for c in chunks if c['x0'] <= X < c['x0'] + c['w']), None)
            if c is None: continue
            sc = c['scale']; x60a = c['x_start'] + (sl[1].start - c['x0']) * sc; y60a = (sl[0].start - c['y0']) * sc
            h60, w60 = int(round(m20.shape[0] * sc)), int(round(m20.shape[1] * sc)); m60 = cv2.resize(m20.astype(np.uint8), (w60, h60), interpolation=cv2.INTER_NEAREST) > 0
            pad = 40; ya, xa = int(round(y60a)) - pad, int(round(x60a)) - pad; yb, xb = ya + h60 + 2 * pad, xa + w60 + 2 * pad
            if ya < 0 or xa < 0 or yb > H60 or xb > W60: continue
            raw = A60[ya:yb, xa:xb]; crop = np.clip(raw - bg, 0, None); mk = np.zeros(crop.shape, bool); mk[pad:pad + h60, pad:pad + w60] = m60
            if (raw[mk] <= 0).mean() > 0.01: continue
            t = window_table(crop, mk, 1.5, 8.0, 24)
            if len(t) < 5: continue
            rec = dict(experiment=exp, image=cname, condition=r.condition, side=r.side, group='edge', label=lab, mag='60x', n_win=len(t), I_mean=float(t[:, 0].mean()), C=float(t[:, 1].mean()), C_iso=float(t[:, 2].mean()))
            for f in (1.18, 1.4):
                td = window_table(degrade(crop, f), mk, 1.5, 8.0, 24); rec[f'C_snr{f}'] = float(td[:, 1].mean()) if len(td) else np.nan
            cell_rows.append(rec)
            for Iw, Cw, Ciw in t: win_rows.append(dict(experiment=exp, image=cname, condition=r.condition, side=r.side, label=lab, I=Iw, C=Cw, C_iso=Ciw))
        del A60
    print(exp, img, 'done', flush=True); del A20, cell, nuc
if '--stats' in sys.argv:
    D = pd.read_csv(os.path.join(out, 'fibre_contrast_cells.csv'), dtype={'experiment': str}); Wd = pd.read_csv(os.path.join(out, 'fibre_contrast_windows60.csv'), dtype={'experiment': str})
else:
    D = pd.DataFrame(cell_rows); Wd = pd.DataFrame(win_rows)
    D.to_csv(os.path.join(out, 'fibre_contrast_cells.csv'), index=False, float_format='%.5g'); Wd.to_csv(os.path.join(out, 'fibre_contrast_windows60.csv'), index=False, float_format='%.5g')
# ---------------- tests
def sheet_test(df, col, label):
    S = df.groupby(['experiment', 'condition', 'side']).agg(v=(col, 'mean'), n=('label', 'size')).reset_index(); S['thz'] = (S.condition == 'withTHz').astype(int); S['lv'] = np.log(S.v)
    r = smf.ols('lv ~ C(experiment) + thz', S).fit(); ci = np.exp(r.conf_int().loc['thz']); e = S.groupby(['experiment', 'thz']).v.mean().unstack()
    return dict(analysis=label, n_cells=len(df), ctrl=S[S.thz == 0].v.mean(), thz=S[S.thz == 1].v.mean(), ratio=np.exp(r.params['thz']), ci_lo=ci[0], ci_hi=ci[1], P=r.pvalues['thz'], per_exp=' / '.join(f'{v:.3f}' for v in (e[1] / e[0]).values), n_sheets=len(S))
T = []
d60 = D[D.mag == '60x']; d20 = D[D.mag == '20x']
T.append(sheet_test(d60, 'C', '60x edge cells (189): C as measured'))
for f in (1.18, 1.4):
    dd = d60.copy(); dd['Cx'] = np.where(dd.condition == 'withTHz', dd[f'C_snr{f}'], dd.C); T.append(sheet_test(dd, 'Cx', f'60x: THz crops degraded to control SNR (factor {f}) vs control'))
T.append(sheet_test(d60, 'C_iso', '60x: isotropic part / intensity'))
T.append(sheet_test(d60, 'I_mean', '60x: mean intensity'))
for g in ['edge', 'follower']:
    T.append(sheet_test(d20[d20.group == g], 'C', f'20x {g} cells: C as measured')); T.append(sheet_test(d20[d20.group == g], 'C_iso', f'20x {g}: isotropic part / intensity'))
# matched absolute intensity (60x windows): bins of I, sheet-level ratio per bin
Wd['bin'] = pd.cut(Wd.I, [0, 300, 450, 650, 950, 1400, 1e9], labels=False)
for b, g in Wd.groupby('bin'):
    S = g.groupby(['experiment', 'condition', 'side']).agg(v=('C', 'mean'), n=('C', 'size')).reset_index(); S = S[S.n >= 20]
    if S.groupby('condition').size().min() < 4: continue
    S['thz'] = (S.condition == 'withTHz').astype(int); S['lv'] = np.log(S.v); r = smf.ols('lv ~ C(experiment) + thz', S).fit(); ci = np.exp(r.conf_int().loc['thz'])
    T.append(dict(analysis=f'60x windows at matched absolute intensity bin {b} (I {g.I.min():.0f}-{g.I.max():.0f})', n_cells=int(len(g)), ctrl=S[S.thz == 0].v.mean(), thz=S[S.thz == 1].v.mean(), ratio=np.exp(r.params['thz']), ci_lo=ci[0], ci_hi=ci[1], P=r.pvalues['thz'], per_exp='', n_sheets=len(S)))
# within-control dependence of C on absolute intensity
c = Wd[Wd.condition == 'woTHz'].copy(); c['q'] = pd.qcut(c.I, 5, labels=False); dep = c.groupby('q').agg(I=('I', 'median'), C=('C', 'mean'), C_iso=('C_iso', 'mean'), n=('C', 'size'))
T = pd.DataFrame(T); T.to_csv(os.path.join(out, 'fibre_contrast_tests.csv'), index=False, float_format='%.4g'); dep.to_csv(os.path.join(out, 'fibre_contrast_control_dependence.csv'))
pd.set_option('display.width', 250); print(T.round(4).to_string()); print(dep.round(4))
# agreement 20x vs 60x C on the same cells
M = d60.merge(d20[['experiment', 'image', 'label', 'C', 'I_mean']].rename(columns={'C': 'C20', 'I_mean': 'I20'}), on=['experiment', 'image', 'label'])
print('C60 vs C20 same cells: r=%.3f rho=%.3f n=%d' % (pearsonr(M.C, M.C20)[0], spearmanr(M.C, M.C20)[0], len(M)))
# ---------------- figure
fig, axs = plt.subplots(1, 4, figsize=(17, 4.2)); COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}
ax = axs[0]; S = d60.groupby(['experiment', 'condition', 'side']).C.mean().reset_index()
for i, cond in enumerate(['woTHz', 'withTHz']):
    v = d60[d60.condition == cond].C; ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, whis=(5, 95)); ax.scatter(np.full((S.condition == cond).sum(), i) + rng.uniform(-0.15, 0.15, (S.condition == cond).sum()), S[S.condition == cond].C, color=COL[cond], zorder=3, s=25)
ax.set_xticks([0, 1]); ax.set_xticklabels(['w/o THz', 'with THz']); ax.set_ylabel('fibre contrast C (60x, per cell)'); ax.set_title('(a) 60x, 189 edge cells; dots = sheet means', fontsize=9)
ax = axs[1]
for cond in ['woTHz', 'withTHz']:
    g = Wd[Wd.condition == cond].copy(); g['q'] = pd.cut(g.I, [0, 300, 450, 650, 950, 1400, 2500, 1e9], labels=False); s = g.groupby('q').agg(I=('I', 'median'), C=('C', 'mean'), se=('C', lambda x: x.std() / np.sqrt(len(x))))
    ax.errorbar(s.I, s.C, yerr=s.se, fmt='o-', color=COL[cond], label=cond)
ax.set_xscale('log'); ax.set_xlabel('window mean intensity (counts, background-subtracted)'); ax.set_ylabel('C per window'); ax.set_title('(b) C vs absolute intensity (same SNR at same x)', fontsize=9); ax.legend(fontsize=8)
ax = axs[2]; S2 = d60.groupby(['experiment', 'condition', 'side']).agg(C=('C', 'mean'), C118=('C_snr1.18', 'mean'), C14=('C_snr1.4', 'mean')).reset_index()
for i, (lab, col) in enumerate([('control', 'C'), ('THz', 'C'), ('THz, SNR/1.18', 'C118'), ('THz, SNR/1.4', 'C14')]):
    g = S2[S2.condition == ('woTHz' if i == 0 else 'withTHz')]; ax.scatter(np.full(len(g), i) + rng.uniform(-0.12, 0.12, len(g)), g[col], color=COL['woTHz' if i == 0 else 'withTHz'], s=25); ax.plot([i - 0.25, i + 0.25], [g[col].mean()] * 2, 'k-')
ax.set_xticks(range(4)); ax.set_xticklabels(['control', 'THz', 'THz\nSNR/1.18', 'THz\nSNR/1.4'], fontsize=8); ax.set_ylabel('C (sheet means)'); ax.set_title('(c) THz crops degraded to control SNR', fontsize=9)
ax = axs[3]; ax.scatter(M.C20, M.C, s=12, c=[COL[c] for c in M.condition]); ax.set_xlabel('C (20x, same cell)'); ax.set_ylabel('C (60x)'); ax.set_title('(d) 20x vs 60x, r = %.2f' % pearsonr(M.C, M.C20)[0], fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_fibre_contrast.png'), dpi=130)
