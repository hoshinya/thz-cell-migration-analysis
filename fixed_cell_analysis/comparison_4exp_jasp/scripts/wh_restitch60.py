"""Gain-free Voronoi mosaics of the 60x phalloidin tiles (positions from stitch_info.json, hot pixels fixed, no gain, no blending).
Usage: python wh_restitch60.py <tiles60 root> <exp prefix e.g. 0919> <out dir>"""
import os, sys, glob, json, numpy as np, tifffile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wh_restitch import mosaic
root, exp, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
for d in sorted(glob.glob(os.path.join(root, f'{exp}_*'))):
    key = os.path.basename(d); parts = key.split('_'); side = parts[-1]; cond = 'THzON' if parts[1] == 'withTHz' else ('THzOFF' if parts[1] == 'woTHz' else parts[1])
    info = json.load(open(os.path.join(d, 'stitch_info.json')))
    files = [os.path.join(d, f) for f in info['files']]; pos = [tuple(p) for p in info['positions_px']]
    m, tid = mosaic(files, pos, tuple(info['output_shape']))
    tifffile.imwrite(os.path.join(out, f'{cond}_{side}_60x.tif'), m, photometric='minisblack')
    tifffile.imwrite(os.path.join(out, f'{cond}_{side}_60x_tileid.tif'), tid, photometric='minisblack')
    json.dump(dict(set=key, files=info['files'], positions=info['positions_px'], json_gains=info['gains'], hot_pixels_replaced=mosaic.n_hot, shape=info['output_shape']),
              open(os.path.join(out, f'{cond}_{side}_60x_restitch.json'), 'w'), indent=1)
    print(key, '->', f'{cond}_{side}_60x.tif', m.shape, 'tiles', len(files), 'hot', sum(mosaic.n_hot), flush=True)
