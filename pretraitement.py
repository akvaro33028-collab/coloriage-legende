"""Pretraitement commun (reproduit a l'identique dans legende-ia.js)."""
import numpy as np

S = 24
N = S * S + 2


def _levels(g):
    v = np.sort(g.ravel())
    n = len(v)
    lo = v[int((n - 1) * 0.01)]
    hi = v[int((n - 1) * 0.90)]
    return lo, hi


def ink_map(g):
    g = np.asarray(g, np.float32)
    lo, hi = _levels(g)
    if hi - lo < 20:
        return None
    return np.clip((hi - g) / (hi - lo), 0, 1)


def _bilinear(img, y, x):
    h, w = img.shape
    if x < 0 or y < 0 or x > w - 1 or y > h - 1:
        return 0.0
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


def _bilinear_grid(img, y, x):
    h, w = img.shape
    inside = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    xc, yc = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    x0, y0 = xc.astype(int), yc.astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = xc - x0, yc - y0
    v = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
         + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)
    return np.where(inside, v, 0.0)


def preprocess(g):
    ink = ink_map(g)
    if ink is None:
        return None
    ys, xs = np.where(ink > 0.5)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    box = ink[y0:y1, x0:x1]
    h, w = box.shape
    side = max(h, w) + 2
    sq = np.zeros((side, side), np.float32)
    oy, ox = (side - h) // 2, (side - w) // 2
    sq[oy:oy + h, ox:ox + w] = box
    k = 3
    step = side / S
    c = (np.arange(S * k) + 0.5) / k * step - 0.5
    yy, xx = np.meshgrid(c, c, indexing='ij')
    out = _bilinear_grid(sq, yy, xx).reshape(S, k, S, k).mean((1, 3))
    asp = float(np.clip(np.log(h / w), -2, 2) / 2)
    return np.concatenate([out.ravel(), [asp, out.mean() * 2]]).astype(np.float32)


def segment(g):
    ink = ink_map(g)
    if ink is None:
        return []
    cols = (ink > 0.5).any(0)
    parts, start = [], None
    for x, c in enumerate(list(cols) + [False]):
        if c and start is None:
            start = x
        elif not c and start is not None:
            parts.append((start, x))
            start = None
    w = g.shape[1]
    return [g[:, max(0, a - 1):min(w, b + 1)] for a, b in parts]


def split_point(g):
    """Coupure candidate d'un bloc trop large (deux symboles colles), ou None."""
    ink = ink_map(g)
    if ink is None:
        return None
    m = ink > 0.5
    ys = np.where(m.any(1))[0]
    xs = np.where(m.any(0))[0]
    if len(xs) == 0:
        return None
    hgt = ys[-1] - ys[0] + 1
    a, b = xs[0], xs[-1] + 1
    wd = b - a
    if wd < 0.8 * hgt or wd < 6:
        return None
    prof = (ink * (ink > 0.3)).sum(0)
    lo, hi = a + int(wd * 0.25), a + int(np.ceil(wd * 0.75))
    return lo + int(np.argmin(prof[lo:hi]))


def _edge(g, y, x):
    h, w = g.shape
    y = np.clip(y, 0, h - 1)
    x = np.clip(x, 0, w - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    return (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x1] * fx * (1 - fy)
            + g[y1, x0] * (1 - fx) * fy + g[y1, x1] * fx * fy)


def warp(g, angle_deg, scale, dx, dy):
    """Rotation/echelle autour du centre + decalage, bords etendus."""
    g = np.asarray(g, np.float32)
    h, w = g.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.radians(angle_deg)
    ca, sa = np.cos(a) / scale, np.sin(a) / scale
    X = xx - cx - dx
    Y = yy - cy - dy
    return _edge(g, sa * X + ca * Y + cy, ca * X - sa * Y + cx)


def blur(g):
    g = np.asarray(g, np.float32)
    p = np.pad(g, 1, mode='edge')
    h = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4
    return (h[:-2] + 2 * h[1:-1] + h[2:]) / 4


def variants(g):
    """Quatre vues legerement differentes d'un meme symbole."""
    g = np.asarray(g, np.float32)
    return [g, warp(g, 0, 1, 1, 1), warp(g, 4, 1.06, 0, 0), blur(warp(g, -3, 0.95, -1, 0))]
