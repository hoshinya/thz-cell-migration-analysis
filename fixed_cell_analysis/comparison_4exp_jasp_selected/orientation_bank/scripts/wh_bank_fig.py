"""Figure (English) + Origin tables for the multi-orientation fibre analysis (line-filter bank).
(a) 60x example crops (Exp. 4 Up, w/o vs with THz), brightness-matched grey + orientation peaks per 2.2-um window
    (red = dominant direction, yellow = additional directions = crossing fibres).
(b) 20x per-cell orientation order, (c) crossing fraction, (d) <cos 2theta>; boxes + sheet means; 8 vs 8 tests.
(e) 60x per band: order (relative to the local edge) and crossing fraction, mean +- SE of 6 sheets.
Usage: python wh_bank_fig.py <out>"""
import os, sys, json, numpy as np, pandas as pd, tifffile
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
sys.path.insert(0, 'wh7'); from wh_orient_bank import responses, peaks
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'axes.axisbelow': True})
COL = {'woTHz': '#2a78d6', 'withTHz': '#eb6834'}; LAB = {'woTHz': 'w/o THz', 'withTHz': 'with THz'}; PX60 = 0.275 * 20 / 60
out = sys.argv[1]; os.makedirs(out, exist_ok=True); BANK = 'cmp4sel_bank'
C = pd.read_csv(f'{BANK}/bank20_cells.csv', dtype={'experiment': str}); T20 = pd.read_csv(f'{BANK}/bank20_tests.csv')
S60 = pd.read_csv(f'{BANK}/bank60_sheets.csv', dtype={'experiment': str}); T60 = pd.read_csv(f'{BANK}/bank60_tests.csv')
# ---- Origin tables
C['x_box'] = C.group.map({'edge': 0, 'follower': 2}) + C.condition.map({'woTHz': 1, 'withTHz': 2}); C['sheet'] = C.experiment.str[4:] + '_' + C.side
C[['x_box', 'group', 'condition', 'experiment', 'side', 'sheet', 'image', 'label', 'n_windows', 'order', 'cos2theta', 'entropy', 'crossing', 'dominance']].to_csv(os.path.join(out, 'bank20_cells_for_origin.csv'), index=False, float_format='%.4f')
off = {('20260910', 'Down'): -0.21, ('20260910', 'Up'): -0.15, ('20260914', 'Down'): -0.09, ('20260914', 'Up'): -0.03, ('20260919', 'Down'): 0.03, ('20260919', 'Up'): 0.09, ('20261022', 'Down'): 0.15, ('20261022', 'Up'): 0.21}
SM = C.groupby(['x_box', 'group', 'condition', 'experiment', 'side', 'sheet']).agg(n_cells=('label', 'size'), order=('order', 'mean'), cos2theta=('cos2theta', 'mean'), entropy=('entropy', 'mean'), crossing=('crossing', 'mean'), dominance=('dominance', 'mean')).reset_index()
SM['x_jitter'] = [round(r.x_box + off[(r.experiment, r.side)], 2) for _, r in SM.iterrows()]; SM.to_csv(os.path.join(out, 'bank20_sheet_means.csv'), index=False, float_format='%.4f')
W60 = S60.pivot_table(index=['band_lo', 'band_hi'], columns=['condition', 'image'], values=['order', 'order_rel', 'cos2delta', 'crossing', 'entropy', 'dominance']); W60.columns = [f'{m}__{c}__{i}' for m, c, i in W60.columns]; W60 = W60.reset_index()
for m in ['order', 'order_rel', 'cos2delta', 'crossing', 'entropy', 'dominance']:
    for c in ['woTHz', 'withTHz']:
        cols = [k for k in W60.columns if k.startswith(f'{m}__{c}__')]; W60[f'{m}__{c}__mean'] = W60[cols].mean(axis=1); W60[f'{m}__{c}__sem'] = W60[cols].std(axis=1, ddof=1) / np.sqrt(W60[cols].notna().sum(axis=1))
W60.to_csv(os.path.join(out, 'bank60_wide.csv'), index=False, float_format='%.4f')
# ---- figure
fig = plt.figure(figsize=(16.5, 9.4)); gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1], width_ratios=[1, 1, 1, 1.15], hspace=0.42, wspace=0.32)
info = json.load(open('cmp4sel_orient/orientation_example/orientation_example_crops.json'))
def example(name, cond, ax_g, ax_o, win=24, sa=1.5, sl_=8.0):
    c = info[name][0]; W = int(30 / PX60); pad = 60
    A = tifffile.imread(f'wh6/x60_raw/{name}.tif').astype(np.float32); valid = morphology.binary_erosion(A > 0, morphology.disk(6))
    As = filters.gaussian(A, 4, preserve_range=True); thr = np.exp(filters.threshold_otsu(np.log1p(As[valid]))); sheet = (As > thr) & valid; del As
    sheet = morphology.remove_small_objects(sheet, 20000); sheet = morphology.remove_small_holes(sheet, 5000)
    bg_all = measure.label((~sheet) & valid); sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; wound = bg_all == sizes.argmax(); bgv = float(np.median(A[wound]))
    y0, x0 = c['y0'], c['x0']; sl = (slice(y0 - pad, y0 + W + pad), slice(x0 - pad, x0 + W + pad)); B = np.clip(A[sl] - bgv, 0, None); grey = np.clip(B / (c['edge_brightness'] * 2.5), 0, 1) ** 0.6; sh = sheet[sl]
    d = ndi.distance_transform_edt(~sheet); yy, xx = np.unravel_index(np.argmax(d * wound), d.shape); patch = np.clip(A[yy - 200:yy + 200, xx - 200:xx + 200] - bgv, 0, None)
    st, ang = responses(B, sa, sl_, 18); st = np.clip(st - st.min(axis=0, keepdims=True), 0, None)
    stn, _ = responses(patch, sa, sl_, 18); stn = np.clip(stn - stn.min(axis=0, keepdims=True), 0, None)
    wm = [stn[:, y:y + win, x:x + win].mean(axis=(1, 2)).max() for y in range(40, 400 - win - 40, win) for x in range(40, 400 - win - 40, win)]; floor = np.percentile(wm, 99)
    g = grey[pad:-pad, pad:-pad]; ax_g.imshow(g, cmap='gray', vmin=0, vmax=1); ax_g.set_axis_off(); ax_g.plot([g.shape[1] - 10 / PX60 - 8, g.shape[1] - 8], [g.shape[0] - 12] * 2, color='w', lw=3)
    ax_o.imshow(g, cmap='gray', vmin=0, vmax=1, alpha=0.7); n2 = nw = 0; lines = []
    for yy_ in range(0, W - win + 1, win):
        for xx_ in range(0, W - win + 1, win):
            s2 = (slice(pad + yy_, pad + yy_ + win), slice(pad + xx_, pad + xx_ + win))
            if sh[s2].mean() < 0.8: continue
            prof = st[:, s2[0], s2[1]].mean(axis=(1, 2)); pk = peaks(prof, 0.5, 0.25, floor)
            if not pk: continue
            nw += 1; n2 += len(pk) >= 2; cy, cx = yy_ + win / 2, xx_ + win / 2
            for i in pk:
                th = ang[i]; L = win * 0.5 * (0.35 + 0.65 * prof[i] / prof.max()); col = '#ff3030' if i == int(np.argmax(prof)) else '#ffd400'
                ax_o.plot([cx - L * np.sin(th), cx + L * np.sin(th)], [cy - L * np.cos(th), cy + L * np.cos(th)], color=col, lw=1.6); lines.append((float(cx), float(cy), float(np.degrees(th)), float(prof[i] / prof.max()), i == int(np.argmax(prof))))
    ax_o.set_axis_off(); ax_o.set_xlim(0, W); ax_o.set_ylim(W, 0)
    # individual panels
    pd_ = os.path.join(out, 'orientation_example_bank'); os.makedirs(pd_, exist_ok=True); h, w_ = g.shape
    for tag, draw in [('grey', False), ('orientations', True)]:
        f2 = plt.figure(figsize=(w_ / 100, h / 100), dpi=100); a2 = f2.add_axes([0, 0, 1, 1]); a2.set_axis_off(); a2.imshow(g, cmap='gray', vmin=0, vmax=1, alpha=(0.7 if draw else 1))
        if draw:
            for cx, cy, thd, rel, main in lines:
                th = np.radians(thd); L = win * 0.5 * (0.35 + 0.65 * rel); a2.plot([cx - L * np.sin(th), cx + L * np.sin(th)], [cy - L * np.cos(th), cy + L * np.cos(th)], color=('#ff3030' if main else '#ffd400'), lw=1.6)
        a2.plot([w_ - 10 / PX60 - 8, w_ - 8], [h - 12] * 2, color='w', lw=3); a2.set_xlim(-0.5, w_ - 0.5); a2.set_ylim(h - 0.5, -0.5); f2.savefig(os.path.join(pd_, f'{cond}_{name}_{tag}.png'), dpi=300); plt.close(f2)
    pd.DataFrame(lines, columns=['x_px', 'y_px', 'angle_deg_from_vertical', 'relative_strength', 'is_dominant']).to_csv(os.path.join(pd_, f'{cond}_{name}_orientations.csv'), index=False)
    return n2, nw
res = {}
for r_, (name, cond) in enumerate([('Cont_Up_60x', 'woTHz'), ('THz_Up_60x', 'withTHz')]):
    axg = fig.add_subplot(gs[r_, 0]); axo = fig.add_subplot(gs[r_, 1]); n2, nw = example(name, cond, axg, axo); res[name] = (n2, nw)
    axg.set_title(f'(a) {LAB[cond]}: phalloidin, 60×, 30 × 30 µm', fontsize=9, loc='left')
    axo.set_title(f'Directions per 2.2-µm window (red dominant, yellow additional)\n≥ 2 directions in {n2}/{nw} windows', fontsize=8.5, loc='left')
def box_panel(ax, m, ylab, title, hline=None, pkey='p_8v8'):
    for g, gi in [('edge', 0), ('follower', 2)]:
        for cond, ci in [('woTHz', 1), ('withTHz', 2)]:
            v = C[(C.group == g) & (C.condition == cond)][m].values; x = gi + ci
            ax.boxplot(v, positions=[x], widths=0.6, showfliers=False, whis=(5, 95), medianprops=dict(color='#0b0b0b', lw=1.6), boxprops=dict(color='#0b0b0b'), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
            s = SM[(SM.group == g) & (SM.condition == cond)]; ax.scatter(s.x_jitter, s[m], s=22, facecolors='none', edgecolors=COL[cond], linewidths=1.2, zorder=4)
        t = T20[(T20.group == g) & (T20.metric == m)].iloc[0]; yb = np.percentile(C[m], 97) + (0.08 if g == 'follower' else 0.02) * (np.percentile(C[m], 99) - np.percentile(C[m], 1))
        ax.plot([gi + 1, gi + 2], [yb] * 2, color='#0b0b0b', lw=0.9); ax.text(gi + 1.5, yb, f'{t.diff_THz:+.3f}, P = {t[pkey]:.3f}', ha='center', va='bottom', fontsize=8)
    if hline is not None: ax.axhline(hline, color='#0b0b0b', lw=0.8, ls='--')
    lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ + 0.12 * (hi_ - lo_))
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(['w/o', 'with', 'w/o', 'with']); ax.text(1.5, -0.16, 'Leading edge', transform=ax.get_xaxis_transform(), ha='center', fontsize=9); ax.text(3.5, -0.16, 'Follower', transform=ax.get_xaxis_transform(), ha='center', fontsize=9)
    ax.set_ylabel(ylab); ax.set_title(title, fontsize=9, loc='left'); ax.grid(axis='x', visible=False)
box_panel(fig.add_subplot(gs[0, 2]), 'order', 'Orientation order of the fibre distribution', '(b) 20×, per cell: orientation order')
box_panel(fig.add_subplot(gs[1, 2]), 'crossing', 'Fraction of windows with ≥ 2 directions', '(c) 20×, per cell: crossing fibres')
box_panel(fig.add_subplot(gs[1, 3]), 'cos2theta', '⟨cos 2θ⟩ (+1 along migration axis, −1 parallel to edge)', '(d) 20×, per cell: direction relative to migration axis', hline=0)
ax = fig.add_subplot(gs[0, 3]); xs = {(0, 2): 0, (2, 10): 1, (10, 30): 2}; ax2 = ax.twinx(); ax2.grid(False)
for m, mk, lab, axx in [('order_rel', 'o', 'order (relative to edge)', ax), ('crossing', 's', 'crossing fraction', ax2)]:
    for cond in ['woTHz', 'withTHz']:
        g = S60[S60.condition == cond]; P = g.pivot_table(index=['band_lo', 'band_hi'], columns='image', values=m).reindex(list(xs.keys())); xo = -0.08 if cond == 'woTHz' else 0.08
        axx.errorbar(np.array(list(xs.values())) + xo, P.mean(axis=1), yerr=P.std(axis=1, ddof=1) / np.sqrt(P.notna().sum(axis=1)), fmt='-' + mk, color=COL[cond], ms=5, capsize=2, lw=1.5, mfc=('white' if m == 'crossing' else COL[cond]), label=f'{LAB[cond]} {lab}')
for (lo, hi), xi in xs.items():
    for m, axx, yo in [('order_rel', ax, 0.01), ('crossing', ax2, 0.01)]:
        t = T60[(T60.band_um == f'{lo}-{hi}') & (T60.metric == m)].iloc[0]; axx.text(xi, S60[S60.band_lo == lo][m].mean() + yo, f'P = {t.p_6v6:.3f}', ha='center', fontsize=7.5, color='#52514e')
ax.set_xticks(list(xs.values())); ax.set_xticklabels(['0–2 µm', '2–10 µm', '10–30 µm']); ax.set_xlabel('Distance from the free edge'); ax.set_ylabel('Orientation order (filled circles)'); ax2.set_ylabel('Crossing fraction (open squares)')
ax.set_title('(e) 60×, per sheet (n = 6): mean ± SE', fontsize=9, loc='left'); h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc='best'); ax.grid(axis='x', visible=False)
fig.suptitle('Fibre orientation distributions from an 18-direction line-filter bank (2.2-µm windows; crossing fibres give several peaks). P: linear model on sheet values, experiment as blocking factor (8 vs 8 sheets at 20×, 6 vs 6 at 60×).', x=0.01, ha='left', fontsize=9.5)
fig.savefig(os.path.join(out, 'fig24_fibre_orientation_bank.png'), dpi=150, bbox_inches='tight'); print(res)
