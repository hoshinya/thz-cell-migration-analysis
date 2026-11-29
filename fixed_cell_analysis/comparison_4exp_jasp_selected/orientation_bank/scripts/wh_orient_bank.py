"""Multi-orientation fibre analysis with an oriented line-filter bank.
At each pixel the image is correlated with elongated 'line detectors' (negative second derivative of an anisotropic Gaussian:
sigma_across ~ fibre half-width, sigma_along ~ several fibre widths) at N equally spaced angles. A bright fibre gives a positive
response at its own angle; where two fibres cross, the response profile over angle has two peaks. Nothing is thresholded for the
orientation distribution: the (non-negative) response profile itself is the local orientation distribution.
Functions
  responses(img, s_across, s_along, n_angles)  -> stack (n_angles, H, W) of non-negative responses, angles in [0, 180)
  window_hist(stack, mask, y0, y1, x0, x1)     -> mean response profile over a window
  peaks(prof, rel=0.5)                          -> angles of local maxima above rel x max (circular)
  summary(prof)                                 -> dict(order, cos2theta, entropy) of the normalised profile
Angle convention: theta is the fibre direction measured from the image row axis (vertical direction = 0), increasing towards +x,
so theta = 90 deg is horizontal. For the wound-healing images the row axis is the migration axis.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

def line_kernel(theta, s_across, s_along):
    """negative second derivative across the line of an anisotropic Gaussian elongated along the line; zero-mean, unit L1 norm"""
    r = int(np.ceil(3 * max(s_across, s_along))); y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    # along-line unit vector (direction theta from the row axis): (dy, dx) = (cos, sin)
    u = y * np.sin(theta) - x * np.cos(theta)     # across-line coordinate
    v = y * np.cos(theta) + x * np.sin(theta)     # along-line coordinate
    g = np.exp(-u ** 2 / (2 * s_across ** 2) - v ** 2 / (2 * s_along ** 2))
    k = (1 - u ** 2 / s_across ** 2) * g          # -d2/du2 of Gaussian (Mexican-hat profile across the line)
    k -= k.mean(); k /= np.abs(k).sum(); return k.astype(np.float32)

def responses(img, s_across, s_along, n_angles=18):
    angles = np.arange(n_angles) * np.pi / n_angles
    out = np.empty((n_angles,) + img.shape, np.float32)
    for i, th in enumerate(angles):
        out[i] = np.clip(fftconvolve(img, line_kernel(th, s_across, s_along), mode='same'), 0, None)
    return out, angles

def window_hist(stack, mask, sl):
    m = mask[sl]
    if m.sum() == 0: return None
    return np.array([stack[i][sl][m].mean() for i in range(stack.shape[0])])

def peaks(prof, rel=0.5, prom=0.25, floor=0.0):
    """circular local maxima >= rel x max that are separated from the global maximum by a dip of at least prom x max"""
    n = len(prof); mx = prof.max(); imax = int(np.argmax(prof)); pk = []
    if mx <= floor: return pk
    for i in range(n):
        if not (prof[i] >= prof[(i - 1) % n] and prof[i] > prof[(i + 1) % n] and prof[i] >= rel * mx): continue
        if i == imax: pk.append(i); continue
        # minimum along the two circular paths between i and imax; the smaller one is the separating dip
        a, b = sorted((i, imax)); path1 = prof[a:b + 1]; path2 = np.concatenate([prof[b:], prof[:a + 1]])
        dip = max(path1.min(), path2.min()) if False else min(path1.min(), path2.min())
        if prof[i] - dip >= prom * mx: pk.append(i)
    return pk

def summary(prof, angles):
    p = prof / prof.sum() if prof.sum() > 0 else np.full_like(prof, 1 / len(prof))
    z = np.sum(p * np.exp(2j * angles))
    ent = -np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(len(p))     # 1 = uniform, 0 = single angle
    return dict(order=float(np.abs(z)), cos2theta=float(z.real), mean_angle_deg=float(np.degrees(np.angle(z) / 2) % 180), entropy=float(ent))
