"""Where is the extra F-actin? Per cell: mean background-subtracted phalloidin signal in stress-fibre pixels (Sato ridge, same recipe as
wh_fibers.py), diffuse cytoplasm (non-fibre), cortex (outer 3 px) and nucleus region; fraction of cytoplasmic signal in fibres.
Raw-tile stacks, per-tile background. Usage: python wh_compartments.py <out_dir>"""
import numpy as np, pandas as pd, tifffile, glob, os, sys
from scipy import ndimage as ndi
from scipy import stats
from skimage import filters, morphology
pd.set_option('display.width', 250)
out = sys.argv[1]; rows = []
for exp, sdir in [('1022', 'wh6/stacks_tiles')]:
    cm_all = pd.read_csv(f'{sdir}/polarity_analysis_cellpose/cell_measurements.csv')
    for f in sorted(glob.glob(f'{sdir}/*_raw*.tif')):
        if f.endswith('_tileid.tif') or 'zlib' in f: continue
        name = os.path.basename(f)[:-4]
        cm = cm_all[cm_all.source_file == name]; img = cm.image.iloc[0]
        PH = tifffile.imread(f)[1].astype(np.float32)
        lab = np.load(f'{sdir}/polarity_analysis_cellpose/{img}_labels.npz'); nuc, cell, fg = lab['nuc'], lab['cell'], lab['fg']
        tid = tifffile.imread(f[:-4] + '_tileid.tif')[1]
        tb = pd.read_csv(f'{sdir}/polarity_analysis_cellpose/{img}_tile_backgrounds.csv'); tb = tb[tb.channel == 'actin']
        bgmap = np.full(PH.shape, cm.background_actin.iloc[0], np.float32)
        for _, r in tb.iterrows(): bgmap[tid == r.tile] = r.background
        P = np.clip(PH - bgmap, 0, None)
        valid = morphology.binary_erosion(PH > 0, morphology.disk(5))
        fgm = (cell > 0) | fg
        bg_all = ndi.label((~fgm) & valid)[0]; sizes = np.bincount(bg_all.ravel()); sizes[0] = 0; wound = bg_all == sizes.argmax()
        As = filters.gaussian(P, 0.7, preserve_range=True)
        ridge = filters.sato(As, sigmas=[1.5, 2.0, 2.5], black_ridges=False)
        inner = morphology.erosion(cell > 0, morphology.disk(3)) & (nuc == 0)
        noise = ridge[wound & ~morphology.dilation(fgm, morphology.disk(10))]
        thr = float(np.median(noise) + 5 * 1.4826 * np.median(np.abs(noise - np.median(noise))))
        fib = (ridge > thr) & (ridge > 1.5 * ndi.median_filter(ridge, size=25)) & inner
        fib = morphology.remove_small_objects(fib, 12)
        cyto = (cell > 0) & (nuc == 0); cortex = cyto & ~inner; diff = inner & ~fib
        idx = np.arange(1, cell.max() + 1)
        m = lambda mask: ndi.mean(P, np.where(mask, cell, 0), idx)
        s = lambda mask: ndi.sum(P, np.where(mask, cell, 0), idx)
        d = pd.DataFrame(dict(label=idx, fib_mean=m(fib), diff_mean=m(diff), cortex_mean=m(cortex), nuc_mean=m(nuc > 0), fib_sum=s(fib), cyto_sum=s(cyto),
                              fib_frac_area=ndi.sum(fib, cell, idx) / np.maximum(ndi.sum(inner, cell, idx), 1)))
        d['fib_frac_signal'] = d.fib_sum / d.cyto_sum; d['fib_over_diff'] = d.fib_mean / d.diff_mean
        d = d.merge(cm[['label', 'condition', 'leading_edge', 'touches_border', 'area_um2', 'actin_mean', 'actin_total']], on='label')
        d = d[~d.touches_border]; d['exp'] = exp; d['image'] = img; rows.append(d)
        print(img, 'ridge thr', round(thr, 4), 'cells', len(d), flush=True)
D = pd.concat([pd.read_csv('wh2/compare3/actin_compartments_cells.csv').assign(exp=lambda d: d.exp.astype(str).str.zfill(4))] + rows); D.to_csv(os.path.join(out, 'actin_compartments_cells.csv'), index=False)
res = []
for exp in ['0910', '0914', '0919', '1022']:
    for grp, sel in [('edge', D.leading_edge), ('follower', ~D.leading_edge)]:
        g = D[(D.exp == exp) & sel]
        for mm in ['actin_mean', 'actin_total', 'area_um2', 'fib_mean', 'diff_mean', 'cortex_mean', 'nuc_mean', 'fib_over_diff', 'fib_frac_area', 'fib_frac_signal']:
            for cc in (['withTHz', 'Jasp'] if exp == '1022' else ['withTHz']):
                x = g[g.condition == cc][mm].dropna(); y = g[g.condition == 'woTHz'][mm].dropna()
                res.append(dict(exp=exp, comparison=f'{cc} vs woTHz', group=grp, metric=mm, n_OFF=len(y), n_ON=len(x), median_OFF=y.median(), median_ON=x.median(), ratio=x.median() / y.median(), p=stats.mannwhitneyu(x, y).pvalue))
R = pd.DataFrame(res); R.to_csv(os.path.join(out, 'actin_compartments_tests.csv'), index=False, float_format='%.4g'); print(R.round(3).to_string())
