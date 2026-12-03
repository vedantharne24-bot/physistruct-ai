"""Synthetic specimens with micro-cracks (2D).

A specimen is a disk of matrix material (mu ~ 1) with smooth density texture,
optional dense inclusions (mu = 1.5), optional pores (mu = 0) and 1-3 thin
cracks (mu = 0). Cracks are smooth random walks with optional branches.

The phantom is generated at high resolution (e.g. 1024^2) for X-ray simulation
and block-averaged to the reconstruction resolution (e.g. 256^2) for
evaluation, which avoids the "inverse crime" of simulating and reconstructing
on the same grid.
"""

import numpy as np
from scipy import ndimage


def _grid(res):
    c = -1.0 + (2.0 * np.arange(res) + 1.0) / res     # pixel centers
    X, Y = np.meshgrid(c, c)                           # img[row=y, col=x]
    return X, Y


def _ellipse(X, Y, cx, cy, a, b, ang):
    ca, sa = np.cos(ang), np.sin(ang)
    u = (X - cx) * ca + (Y - cy) * sa
    v = -(X - cx) * sa + (Y - cy) * ca
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0


def _random_point_in_disk(rng, r_max):
    r = r_max * np.sqrt(rng.uniform())
    a = rng.uniform(0, 2 * np.pi)
    return r * np.cos(a), r * np.sin(a)


def _walk(rng, start, angle, length, turn_std, step, r_max, square=None):
    """Smooth random walk; returns an (n, 2) array of centerline points.
    Stops at radius r_max, or at half-width `square` for square specimens."""
    sigma = turn_std * np.sqrt(step / 0.02)
    pts = [np.asarray(start, dtype=np.float64)]
    for _ in range(int(length / step)):
        angle += rng.normal(0.0, sigma)
        p = pts[-1] + step * np.array([np.cos(angle), np.sin(angle)])
        if (np.abs(p).max() > square) if square is not None else (np.hypot(*p) > r_max):
            break
        pts.append(p)
    return np.array(pts), angle


def _rasterize(paths, width_hr, res):
    """Thick polyline mask: pixels within width/2 of any centerline point."""
    centerline = np.zeros((res, res), dtype=bool)
    for pts in paths:
        ij = np.clip(((pts + 1.0) * 0.5 * res).astype(int), 0, res - 1)
        centerline[ij[:, 1], ij[:, 0]] = True
    dist = ndimage.distance_transform_edt(~centerline)
    return dist < width_hr / 2.0


def _block_mean(img, f):
    r = img.shape[0] // f
    return img.reshape(r, f, r, f).mean(axis=(1, 3))


def generate_phantom_2d(seed: int, cfg: dict) -> dict:
    """Generate one specimen.

    Returns a dict with
      mu_hr   (hi_res, hi_res) float32  attenuation for simulation
      mu      (res, res) float32        attenuation at reconstruction res
      crack   (res, res) bool           ground-truth crack mask
      crack_labels (res, res) uint8     index (1..n) of the crack each pixel belongs to
      object  (res, res) bool           specimen support
      ignore  (res, res) bool           pore regions excluded from crack metrics
      meta    dict                      seed and per-crack parameters
    """
    d, p = cfg["data"], cfg["phantom"]
    hr, res, R = d["hi_res"], d["recon_res"], d["object_radius"]
    f = hr // res
    rng = np.random.default_rng(seed)
    X, Y = _grid(hr)
    # specimen shape: disk (default) or square cross-section (distribution-shift tests)
    square = p.get("shape", "disk") == "square"
    hw = d.get("half_width", 0.62)
    walk_sq = hw - 0.04 if square else None
    obj = ((np.abs(X) < hw) & (np.abs(Y) < hw)) if square else (X ** 2 + Y ** 2 < R ** 2)

    def place(r):
        if square:
            s = hw * r / R
            return tuple(rng.uniform(-s, s, size=2))
        return _random_point_in_disk(rng, r)

    # Matrix with smooth low-frequency texture
    tex = ndimage.gaussian_filter(rng.standard_normal((hr, hr)), sigma=hr / 16)
    tex = tex / (tex.std() + 1e-12)
    mu = p["mu_matrix"] * (1.0 + p["texture_std"] * tex)

    meta = {"seed": seed, "inclusions": [], "pores": [], "cracks": []}

    for _ in range(rng.integers(p["n_inclusions"][0], p["n_inclusions"][1] + 1)):
        cx, cy = place(0.7)
        a, b = rng.uniform(0.015, 0.05, size=2)
        ang = rng.uniform(0, np.pi)
        mu[_ellipse(X, Y, cx, cy, a, b, ang)] = p["mu_inclusion"]
        meta["inclusions"].append([cx, cy, a, b, ang])

    pores = np.zeros((hr, hr), dtype=bool)
    for _ in range(rng.integers(p["n_pores"][0], p["n_pores"][1] + 1)):
        cx, cy = place(0.75)
        a, b = rng.uniform(0.01, 0.035, size=2)
        ang = rng.uniform(0, np.pi)
        pores |= _ellipse(X, Y, cx, cy, a, b, ang)
        meta["pores"].append([cx, cy, a, b, ang])
    mu[pores] = 0.0

    cracks = np.zeros((hr, hr), dtype=bool)
    crack_list = []                                    # per-crack hi-res masks
    step = 1.0 / hr                                    # half a hi-res pixel
    for _ in range(rng.integers(p["n_cracks"][0], p["n_cracks"][1] + 1)):
        width_px = int(rng.choice(p["crack_width_px"]))
        length = rng.uniform(*p["crack_length"])
        start = place(0.6)
        angle = rng.uniform(0, 2 * np.pi)
        main, _ = _walk(rng, start, angle, length, p["crack_turn_std"], step, R - 0.04, walk_sq)
        paths = [main]
        branched = bool(rng.uniform() < p["branch_prob"] and len(main) > 20)
        if branched:
            k = int(rng.uniform(0.3, 0.7) * len(main))
            d0 = main[min(k + 1, len(main) - 1)] - main[k]
            base_ang = np.arctan2(d0[1], d0[0])
            off = rng.uniform(0.4, 0.9) * rng.choice([-1, 1])
            branch, _ = _walk(rng, main[k], base_ang + off,
                              length * rng.uniform(0.3, 0.6),
                              p["crack_turn_std"], step, R - 0.04, walk_sq)
            paths.append(branch)
        one = _rasterize(paths, width_px * f, hr)
        cracks |= one
        crack_list.append(one)
        meta["cracks"].append({"width_px": width_px, "length": float(length),
                               "branched": branched,
                               "n_points": int(sum(len(q) for q in paths))})
    mu[cracks] = 0.0
    mu[~obj] = 0.0
    mu = mu.astype(np.float32)

    obj_lr = _block_mean(obj.astype(np.float32), f) > 0.5
    crack_lr = (_block_mean(cracks.astype(np.float32), f) >= 0.35) & obj_lr
    pore_lr = _block_mean(pores.astype(np.float32), f) > 0.0
    ignore_lr = ndimage.binary_dilation(pore_lr, iterations=2)
    labels_lr = np.zeros((res, res), dtype=np.uint8)   # 1..n: which crack, 0: none
    for i, one in enumerate(crack_list):
        labels_lr[(_block_mean(one.astype(np.float32), f) >= 0.35) & crack_lr] = i + 1

    return {
        "mu_hr": mu,
        "mu": _block_mean(mu, f).astype(np.float32),
        "crack": crack_lr,
        "crack_labels": labels_lr,
        "object": obj_lr,
        "ignore": ignore_lr,
        "meta": meta,
    }
