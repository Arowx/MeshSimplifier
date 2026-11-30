import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
import numpy as np
from numba import njit
from scipy.spatial import cKDTree

RES = 320


@njit(cache=True)
def _raster(xy, z, F, W, H):
    depth = np.full((H, W), 1e30)
    fid = np.full((H, W), -1, np.int64)
    bary = np.zeros((H, W, 3))
    for t in range(F.shape[0]):
        i0, i1, i2 = F[t, 0], F[t, 1], F[t, 2]
        x0, y0, x1, y1, x2, y2 = xy[i0, 0], xy[i0, 1], xy[i1, 0], xy[i1, 1], xy[i2, 0], xy[i2, 1]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        xmin = max(int(np.floor(min(x0, x1, x2))), 0); xmax = min(int(np.ceil(max(x0, x1, x2))), W - 1)
        ymin = max(int(np.floor(min(y0, y1, y2))), 0); ymax = min(int(np.ceil(max(y0, y1, y2))), H - 1)
        for py in range(ymin, ymax + 1):
            for px in range(xmin, xmax + 1):
                sx, sy = px + 0.5, py + 0.5
                w0 = ((x1 - sx) * (y2 - sy) - (x2 - sx) * (y1 - sy)) / area
                w1 = ((x2 - sx) * (y0 - sy) - (x0 - sx) * (y2 - sy)) / area
                w2 = 1.0 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                d = w0 * z[i0] + w1 * z[i1] + w2 * z[i2]
                if d < depth[py, px]:
                    depth[py, px] = d; fid[py, px] = t
                    bary[py, px, 0] = w0; bary[py, px, 1] = w1; bary[py, px, 2] = w2
    return fid, bary


def views():
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
            (1, 1, 1), (-1, 0.5, -1)]
    return [np.array(d, float) / np.linalg.norm(d) for d in dirs]


def _basis(d):
    up = np.array([0, 1.0, 0]) if abs(d[1]) < 0.9 else np.array([0, 0, 1.0])
    r = np.cross(up, d); r /= np.linalg.norm(r)
    u = np.cross(d, r)
    return r, u


def render(V, F, uv, tex, frame, d, res=RES):
    """Returns (shade, albedo) images. shade: flat-lit geometry; albedo: unlit texture."""
    c, rad = frame
    r, u = _basis(d)
    X = V - c
    xy = np.stack([(X @ r) / rad * 0.5 * res + res / 2, res / 2 - (X @ u) / rad * 0.5 * res], 1)
    z = -(X @ d)
    fid, bary = _raster(xy, z, F.astype(np.int64), res, res)
    mask = fid >= 0
    shade = np.zeros((res, res)); alb = np.zeros((res, res, 3))
    if mask.any():
        f = fid[mask]
        a, b, cc = V[F[f, 0]], V[F[f, 1]], V[F[f, 2]]
        n = np.cross(b - a, cc - a); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        L = d + 0.6 * u + 0.3 * r; L /= np.linalg.norm(L)
        shade[mask] = 0.15 + 0.85 * np.abs(n @ L)
        if uv is not None and tex is not None:
            bc = bary[mask]
            t = (uv[F[f, 0]] * bc[:, :1] + uv[F[f, 1]] * bc[:, 1:2] + uv[F[f, 2]] * bc[:, 2:])
            H, W = tex.shape[:2]
            tx = (np.mod(t[:, 0], 1.0) * (W - 1)).astype(int)
            ty = ((1 - np.mod(t[:, 1], 1.0)) * (H - 1)).astype(int)
            alb[mask] = tex[ty, tx]
    return shade, alb, mask


def frame_of(V):
    c = 0.5 * (V.max(0) + V.min(0))
    rad = np.linalg.norm(V - c, axis=1).max() * 1.05
    return c, rad


def reference_renders(V, F, uv, tex):
    fr = frame_of(V)
    return fr, [render(V, F, uv, tex, fr, d) for d in views()]


def image_error(refs, fr, V, F, uv, tex):
    """PSNR (dB) of flat-shaded geometry and of unlit texture, averaged MSE over views."""
    ms, ma = [], []
    for (rs, ra, rm), d in zip(refs, views()):
        s, a, m = render(V, F, uv, tex, fr, d)
        ms.append(np.mean((s - rs) ** 2))
        if uv is not None:
            ma.append(np.mean((a - ra) ** 2))
    ps = 10 * np.log10(1 / max(np.mean(ms), 1e-12))
    pa = 10 * np.log10(1 / max(np.mean(ma), 1e-12)) if ma else np.nan
    return ps, pa


def sample_surface(V, F, n, rng):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    p = ar / ar.sum()
    idx = rng.choice(len(F), n, p=p)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    return (1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx] + (s * r2)[:, None] * c[idx]


def geo_error(Vr, Fr, V, F, diag, n=60000, ref_cache={}):
    """Symmetric Hausdorff and mean distance (% of bbox diagonal), dense point sampling."""
    key = (id(Vr), len(Fr))
    if key not in ref_cache:
        ref_cache.clear()
        S = sample_surface(Vr, Fr, 4 * n, np.random.default_rng(1))
        ref_cache[key] = (S, cKDTree(S))
    Sr, Tr = ref_cache[key]
    # independent stream for the LOD, so results do not depend on which method ran first
    Sl = sample_surface(V, F, 4 * n, np.random.default_rng(2))
    Tl = cKDTree(Sl)
    d1 = Tl.query(Sr[:n])[0]
    d2 = Tr.query(Sl[:n])[0]
    return 100 * max(d1.max(), d2.max()) / diag, 100 * 0.5 * (d1.mean() + d2.mean()) / diag


def tri_quality(V, F):
    """Mean radius ratio (1 = equilateral) and % slivers (< 0.1)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    la, lb, lc = np.linalg.norm(b - c, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(a - b, axis=1)
    s = 0.5 * (la + lb + lc)
    area = np.sqrt(np.maximum(s * (s - la) * (s - lb) * (s - lc), 0))
    q = 8 * area ** 2 / np.maximum(s * la * lb * lc, 1e-30)  # 2r/R
    return q.mean(), 100 * (q < 0.1).mean()
