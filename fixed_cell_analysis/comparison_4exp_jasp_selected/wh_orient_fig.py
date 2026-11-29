"""Figure draft + Origin tables for fibre orientation / order.
(a) 60x example crops (1022 Cont_Up vs THz_Up): grey (brightness-matched: scaled to each image's edge brightness) and orientation map
    (hue = local fibre orientation, saturation = coherency, value = intensity). Crop = the 50-um edge segment whose 2-10 um coherency is
    closest to the image median; 30 x 30 um from the free edge inward.
(b-d) 20x per-cell coherency, order, cos2theta (selected cells, 4 experiments) with sheet means; 8 vs 8 tests annotated.
(e) 60x coherency and order per distance band, mean +- SE of 6 sheets.
Usage: python wh_orient_fig.py <out>"""
import os, sys, numpy as np, pandas as pd, tifffile
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
import statsmodels.formula.api as smf
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']; plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LAB = {'woTHz': 'w/o THz', 'withTHz': 'with THz'}; PX60 = 0.275 * 20 / 60
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
SRC20 = os.environ.get('SRC20', 'cmp4sel_orient/bp20'); SRC60 = os.environ.get('SRC60', 'cmp4sel_edge60/orient_bp')
C = pd.read_csv(f'{SRC20}/orient20_cells.csv', dtype={'experiment': str}); T20 = pd.read_csv(f'{SRC20}/orient20_tests.csv')
S60 = pd.read_csv(f'{SRC60}/edge60_orient_sheets.csv', dtype={'experiment': str}); T60 = pd.read_csv(f'{SRC60}/edge60_orient_tests.csv')
# ---- Origin tables
C['x_box'] = C.group.map({'edge': 0, 'follower': 2}) + C.condition.map({'woTHz': 1, 'withTHz': 2}); C['sheet'] = C.experiment.str[4:] + '_' + C.side
C[['x_box', 'group', 'condition', 'experiment', 'side', 'sheet', 'image', 'label', 'coherency', 'order', 'cos2theta', 'intensity_mean']].to_csv(os.path.join(out, 'orient20_cells_for_origin.csv'), index=False, float_format='%.4f')
off = {('20260910', 'Down'): -0.21, ('20260910', 'Up'): -0.15, ('20260914', 'Down'): -0.09, ('20260914', 'Up'): -0.03, ('20260919', 'Down'): 0.03, ('20260919', 'Up'): 0.09, ('20261022', 'Down'): 0.15, ('20261022', 'Up'): 0.21}
SM = C.groupby(['x_box', 'group', 'condition', 'experiment', 'side', 'sheet']).agg(n_cells=('label', 'size'), coherency=('coherency', 'mean'), order=('order', 'mean'), cos2theta=('cos2theta', 'mean')).reset_index()
SM['x_jitter'] = [round(r.x_box + off[(r.experiment, r.side)], 2) for _, r in SM.iterrows()]
SM.to_csv(os.path.join(out, 'orient20_sheet_means.csv'), index=False, float_format='%.4f')
W60 = S60.pivot_table(index=['band_lo', 'band_hi'], columns=['condition', 'image'], values=['coherency_mean', 'order_segments', 'cos2delta'])
W60.columns = [f'{m}__{c}__{i}' for m, c, i in W60.columns]; W60 = W60.reset_index()
for m in ['coherency_mean', 'order_segments', 'cos2delta']:
    for c in ['woTHz', 'withTHz']:
        cols = [k for k in W60.columns if k.startswith(f'{m}__{c}__')]; W60[f'{m}__{c}__mean'] = W60[cols].mean(axis=1); W60[f'{m}__{c}__sem'] = W60[cols].std(axis=1, ddof=1) / np.sqrt(W60[cols].notna().sum(axis=1))
W60.to_csv(os.path.join(out, 'edge60_orient_wide.csv'), index=False, float_format='%.4f')
# ---- figure
fig = plt.figure(figsize=(16.5, 9.4)); gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1], width_ratios=[1, 1, 1, 1.15], hspace=0.42, wspace=0.32)
# (a) 60x examples
def crop_and_map(name, exp_src, step=12):
    A = tifffile.imread(f'{exp_src}/{name}.tif').astype(np.float32); valid = morphology.binary_erosion(A > 0, morphology.disk(6))
    As = filters.gaussian(A, 4, preserve_range=True); thr = np.exp(filters.threshold_otsu(np.log1p(As[valid]))); sheet = (As > thr) & valid; del As
    sheet = morphology.remove_small_objects(sheet, 20000); sheet = morphology.remove_small_holes(sheet, 5000)
    bg_all = measure.label((~sheet) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; wound = bg_all == sizes.argmax()
    B = np.clip(A - np.median(A[wound]), 0, None); edge = morphology.dilation(wound, morphology.disk(2)) & sheet
    din = ndi.distance_transform_edt(sheet) * PX60; Ie = float(np.median(B[sheet & (din <= 2)]))
    dm = ndi.distance_transform_edt(~edge) * PX60
    Is = filters.gaussian(B, 1.5, preserve_range=True) - filters.gaussian(B, 8.0, preserve_range=True); Iy = ndi.sobel(Is, axis=0); Ix = ndi.sobel(Is, axis=1); del Is
    Jyy = filters.gaussian(Iy * Iy, 16.0); Jxx = filters.gaussian(Ix * Ix, 16.0); Jyx = filters.gaussian(Iy * Ix, 16.0)
    coh = np.sqrt((Jyy - Jxx) ** 2 + 4 * Jyx ** 2) / (Jyy + Jxx + 1e-12)
    lam = sheet & (dm >= 2) & (dm < 10); W = int(30 / PX60); ey, ex = np.where(edge); segs = np.unique(np.floor(ex * PX60 / 50).astype(int)); cands = []
    for s_ in segs:
        x0 = int(s_ * 50 / PX60) + (int(50 / PX60) - W) // 2
        if x0 < 0 or x0 + W > A.shape[1]: continue
        ey2 = np.where(edge[:, x0:x0 + W])[0]
        if len(ey2) < W // 2: continue
        yc = int(np.median(ey2)); wb = wound[:, x0:x0 + W][min(yc + 20, A.shape[0] - 1):].mean() > wound[:, x0:x0 + W][:max(yc - 20, 1)].mean()
        y0 = yc - W + 12 if wb else yc - 12; y0 = max(0, min(y0, A.shape[0] - W)); sl = (slice(y0, y0 + W), slice(x0, x0 + W))
        if not valid[sl].all() or not (0.55 < sheet[sl].mean() < 0.9) or lam[sl].sum() < 3000: continue
        if (np.percentile(ey2, 90) - np.percentile(ey2, 10)) > W * 0.6: continue   # avoid strongly tilted edges
        cands.append((s_, float(coh[sl][lam[sl]].mean()), sl, wb))
    if not cands:   # fall back: drop the straightness criterion
        for s_ in segs:
            x0 = int(s_ * 50 / PX60) + (int(50 / PX60) - W) // 2
            if x0 < 0 or x0 + W > A.shape[1]: continue
            ey2 = np.where(edge[:, x0:x0 + W])[0]
            if len(ey2) < W // 2: continue
            yc = int(np.median(ey2)); wb = wound[:, x0:x0 + W][min(yc + 20, A.shape[0] - 1):].mean() > wound[:, x0:x0 + W][:max(yc - 20, 1)].mean()
            y0 = yc - W + 12 if wb else yc - 12; y0 = max(0, min(y0, A.shape[0] - W)); sl = (slice(y0, y0 + W), slice(x0, x0 + W))
            if not valid[sl].all() or not (0.55 < sheet[sl].mean() < 0.9) or lam[sl].sum() < 3000: continue
            cands.append((s_, float(coh[sl][lam[sl]].mean()), sl, wb))
    print(name, 'candidates', len(cands))
    med = np.median([c[1] for c in cands]); cands = sorted(cands, key=lambda c: abs(c[1] - med)); crop_and_map.alt = cands[1:3]; s_, cl, sl, wb = cands[0]
    g = B[sl]; grey = np.clip(g / (Ie * 2.5), 0, 1) ** 0.6
    if not wb: grey = grey[::-1]; flip = True
    else: flip = False
    # orientation glyphs: mean tensor per step x step window
    gl = []
    for yy in range(0, W - step + 1, step):
        for xx in range(0, W - step + 1, step):
            w = (slice(sl[0].start + yy, sl[0].start + yy + step), slice(sl[1].start + xx, sl[1].start + xx + step))
            if sheet[w].mean() < 0.8: continue
            py, px_ = sl[0].start + yy + step // 2, sl[1].start + xx + step // 2
            jyy, jxx, jyx = Jyy[py, px_], Jxx[py, px_], Jyx[py, px_]; c = np.sqrt((jyy - jxx) ** 2 + 4 * jyx ** 2) / (jyy + jxx + 1e-12)
            psi = 0.5 * np.arctan2(2 * jyx, jyy - jxx) + np.pi / 2      # fibre direction (row-axis angle)
            cy, cx = yy + step / 2, xx + step / 2
            if flip: cy = W - cy; psi = -psi
            L = step * 0.55 * (0.3 + c); gl.append((cx - L * np.sin(psi), cy - L * np.cos(psi), cx + L * np.sin(psi), cy + L * np.cos(psi), c))
    ed = edge[sl]; ed = ed[::-1] if flip else ed
    return grey, gl, ed, dict(segment=int(s_), x0=int(sl[1].start), y0=int(sl[0].start), flipped_vertically=bool(flip), Ie=Ie, coh_lam=cl)
axs_a = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
info = {}
for r_, (name, cond) in enumerate([('Cont_Up_60x', 'woTHz'), ('THz_Up_60x', 'withTHz')]):
    grey, gl, ed, inf = crop_and_map(name, 'wh6/x60_raw'); info[name] = inf
    ax = axs_a[2 * r_]; ax.imshow(grey, cmap='gray', vmin=0, vmax=1); ax.set_title(f'(a) {LAB[cond]}: phalloidin, 60×, 30 × 30 µm', fontsize=9, loc='left'); ax.set_axis_off()
    ax.plot([grey.shape[1] - 10 / PX60 - 8, grey.shape[1] - 8], [grey.shape[0] - 12] * 2, color='w', lw=3)
    ax = axs_a[2 * r_ + 1]; ax.imshow(grey, cmap='gray', vmin=0, vmax=1, alpha=0.75)
    yy, xx = np.where(ed); ax.scatter(xx, yy, s=0.3, color='#00e5ff')
    for x1, y1, x2, y2, c in gl: ax.plot([x1, x2], [y1, y2], color=plt.cm.autumn(1 - min(c * 1.4, 1)), lw=1.6)
    ax.set_title(f'Local fibre orientation (length, colour = coherency); lamella coherency {inf["coh_lam"]:.2f}', fontsize=9, loc='left'); ax.set_axis_off()
    # individual panels for the paper (no titles) + raw 16-bit crop
    pd_ = os.path.join(out, 'orientation_example'); os.makedirs(pd_, exist_ok=True); h, w_ = grey.shape
    for tag, draw in [('grey', False), ('orientation', True)]:
        f2 = plt.figure(figsize=(w_ / 100, h / 100), dpi=100); a2 = f2.add_axes([0, 0, 1, 1]); a2.set_axis_off(); a2.imshow(grey, cmap='gray', vmin=0, vmax=1, alpha=(0.75 if draw else 1))
        if draw:
            a2.scatter(xx, yy, s=0.3, color='#00e5ff')
            for x1, y1, x2, y2, c in gl: a2.plot([x1, x2], [y1, y2], color=plt.cm.autumn(1 - min(c * 1.4, 1)), lw=1.6)
        a2.plot([w_ - 10 / PX60 - 8, w_ - 8], [h - 12] * 2, color='w', lw=3); a2.set_xlim(-0.5, w_ - 0.5); a2.set_ylim(h - 0.5, -0.5)
        f2.savefig(os.path.join(pd_, f'{cond}_{name}_{tag}.png'), dpi=300); plt.close(f2)
    raw = tifffile.imread(f'wh6/x60_raw/{name}.tif')[inf['y0']:inf['y0'] + h, inf['x0']:inf['x0'] + w_]
    tifffile.imwrite(os.path.join(pd_, f'{cond}_{name}_crop_raw16bit.tif'), raw[::-1] if inf['flipped_vertically'] else raw)
# colour wheel legend
# alternative example crops (2nd and 3rd nearest to the median coherency) for choosing the paper panel
def export_crop(name, cond, sl, wb, B, sheet, edge, Jyy, Jxx, Jyx, Ie, tag):
    pass
# (b-d) 20x boxes
def box_panel(ax, m, ylab, title, hline=None):
    for g, gi in [('edge', 0), ('follower', 2)]:
        for cond, ci in [('woTHz', 1), ('withTHz', 2)]:
            v = C[(C.group == g) & (C.condition == cond)][m].values; x = gi + ci
            ax.boxplot(v, positions=[x], widths=0.6, showfliers=False, whis=(5, 95), medianprops=dict(color='#0b0b0b', lw=1.6), boxprops=dict(color='#0b0b0b'), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
            s = SM[(SM.group == g) & (SM.condition == cond)]; ax.scatter(s.x_jitter, s[m], s=22, facecolors='none', edgecolors=COL[cond], linewidths=1.2, zorder=4)
        t = T20[(T20.group == g) & (T20.metric == m)].iloc[0]; ymax = np.percentile(C[m], 96) * (1.0 if g == 'edge' else 1.0)
        yb = ymax + (0.06 if g == 'follower' else 0.0) * (C[m].max() - C[m].min())
        ax.plot([gi + 1, gi + 2], [yb] * 2, color='#0b0b0b', lw=0.9); ax.text(gi + 1.5, yb, f'{t.diff_THz:+.3f}, P = {t.p_8v8:.3f}', ha='center', va='bottom', fontsize=8)
    if hline is not None: ax.axhline(hline, color='#0b0b0b', lw=0.8, ls='--')
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(['w/o', 'with', 'w/o', 'with']); ax.text(1.5, -0.16, 'Leading edge', transform=ax.get_xaxis_transform(), ha='center', fontsize=9); ax.text(3.5, -0.16, 'Follower', transform=ax.get_xaxis_transform(), ha='center', fontsize=9)
    ax.set_ylabel(ylab); ax.set_title(title, fontsize=9, loc='left'); ax.grid(axis='x', visible=False)
box_panel(fig.add_subplot(gs[0, 2]), 'coherency', 'Coherency (local parallelness)', '(b) 20×, per cell: coherency')
box_panel(fig.add_subplot(gs[1, 2]), 'order', 'Orientation order (alignment to one axis per cell)', '(c) 20×, per cell: orientation order')
box_panel(fig.add_subplot(gs[1, 3]), 'cos2theta', '⟨cos 2θ⟩ (+1 along migration axis, −1 parallel to edge)', '(d) 20×, per cell: direction relative to the migration axis', hline=0)
# (e) 60x by band
ax = fig.add_subplot(gs[0, 3]); xs = {(0, 2): 0, (2, 10): 1, (10, 30): 2}
for m, mk, lab in [('coherency_mean', 'o', 'coherency'), ('order_segments', 's', 'order (50-µm segments)')]:
    for cond in ['woTHz', 'withTHz']:
        g = S60[S60.condition == cond]; P = g.pivot_table(index=['band_lo', 'band_hi'], columns='image', values=m).reindex(list(xs.keys()))
        xo = -0.08 if cond == 'woTHz' else 0.08
        ax.errorbar(np.array(list(xs.values())) + xo, P.mean(axis=1), yerr=P.std(axis=1, ddof=1) / np.sqrt(P.notna().sum(axis=1)), fmt='-' + mk, color=COL[cond], ms=5, capsize=2, lw=1.5, mfc=('white' if m == 'order_segments' else COL[cond]), label=f'{LAB[cond]} {lab}')
for (lo, hi), xi in xs.items():
    for m, yoff in [('coherency_mean', 0.025), ('order_segments', -0.075)]:
        t = T60[(T60.band_um == f'{lo}-{hi}') & (T60.metric == m)].iloc[0]; ax.text(xi, (S60[(S60.band_lo == lo)][m].mean()) + yoff, f'P = {t.p_6v6:.3f}', ha='center', fontsize=7.5, color='#52514e')
ax.set_xticks(list(xs.values())); ax.set_xticklabels(['0–2 µm', '2–10 µm', '10–30 µm']); ax.set_xlabel('Distance from the free edge'); ax.set_ylabel('Coherency / orientation order'); ax.set_title('(e) 60×, per sheet (n = 6): mean ± SE', fontsize=9, loc='left'); ax.legend(fontsize=7.5, frameon=False, loc='lower left'); ax.grid(axis='x', visible=False)
fig.suptitle('Fibre orientation (structure tensor on band-pass-filtered phalloidin images, integration σ 1.5 µm). P: linear model on sheet values with experiment as blocking factor (8 vs 8 sheets at 20×, 6 vs 6 at 60×).', x=0.01, ha='left', fontsize=9.5)
fig.savefig(os.path.join(out, 'fig23_fibre_orientation.png'), dpi=150, bbox_inches='tight')
import json; json.dump(info, open(os.path.join(out, 'fig23_example_crops.json'), 'w'), indent=1)
print(info)
