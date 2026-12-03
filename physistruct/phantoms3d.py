"""Synthetic 3D specimens with surface cracks.

A specimen is a cylinder (axis z) of matrix material with smooth 3D density
texture, optional dense inclusions and pores, and 1-3 cracks. Each crack is a
thin sheet around a curved, rough surface patch (an elliptical "penny" crack
with random orientation, bending and surface roughness), which is how real
micro-fractures look in CT.

Generated at high resolution (e.g. 256^3) for simulation and block-averaged to
the reconstruction resolution (e.g. 128^3) for evaluation. The volume is indexed
vol[z, y, x] with coordinates in [-1, 1]^3.
"""

import numpy as np
from scipy import ndimage


def _grid3(res):
    c = (-1.0 + (2.0 * np.arange(res) + 1.0) / res).astype(np.float32)
    return c[:, None, None], c[None, :, None], c[None, None, :]   # Z, Y, X (broadcast)


def _random_frame(rng):
    """Random orthonormal frame (e1, e2, n) with n uniform on the sphere."""
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2, n


def _block_mean3(v, f):
    r = v.shape[0] // f
    return v.reshape(r, f, r, f, r, f).mean(axis=(1, 3, 5))


def generate_phantom_3d(seed: int, cfg: dict) -> dict:
    """Returns mu_hr (float32, hi-res, for simulation only) plus the low-res
    mu, crack, crack_labels, object, ignore arrays and a meta dict."""
    d, p = cfg["data"], cfg["phantom"]
    hr, res = d["hi_res"], d["recon_res"]
    R, H = d["object_radius"], d["object_half_height"]
    f = hr // res
    vox = 2.0 / res                                     # one reconstruction voxel
    rng = np.random.default_rng(seed)
    Z, Y, X = _grid3(hr)
    obj = (X ** 2 + Y ** 2 < R ** 2) & (np.abs(Z) < H)

    tex = ndimage.gaussian_filter(rng.standard_normal((hr, hr, hr)).astype(np.float32), sigma=hr / 16)
    tex /= tex.std() + 1e-12
    mu = (p["mu_matrix"] * (1.0 + p["texture_std"] * tex)).astype(np.float32)
    del tex
    meta = {"seed": seed, "inclusions": [], "pores": [], "cracks": []}

    def blob(r_range):
        c = [rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.6 * H, 0.6 * H)]
        a = rng.uniform(*r_range, size=3)
        m = ((X - c[0]) / a[0]) ** 2 + ((Y - c[1]) / a[1]) ** 2 + ((Z - c[2]) / a[2]) ** 2 <= 1
        return m, c + list(a)

    for _ in range(rng.integers(p["n_inclusions"][0], p["n_inclusions"][1] + 1)):
        m, prm = blob(p["inclusion_radius"])
        mu[m] = p["mu_inclusion"]
        meta["inclusions"].append(prm)
    pores = np.zeros((hr, hr, hr), dtype=bool)
    for _ in range(rng.integers(p["n_pores"][0], p["n_pores"][1] + 1)):
        m, prm = blob(p["pore_radius"])
        pores |= m
        meta["pores"].append(prm)
    mu[pores] = 0.0

    cracks = np.zeros((hr, hr, hr), dtype=bool)
    crack_list = []
    inner = (X ** 2 + Y ** 2 < (R - 0.04) ** 2) & (np.abs(Z) < H - 0.04)
    for _ in range(rng.integers(p["n_cracks"][0], p["n_cracks"][1] + 1)):
        width_vox = int(rng.choice(p["crack_width_vox"]))
        a = rng.uniform(*p["crack_radius"])
        b = a * rng.uniform(*p["crack_aspect"])
        bend = rng.uniform(-p["crack_bend"], p["crack_bend"])
        r0 = 0.5 * np.sqrt(rng.uniform())
        ang = rng.uniform(0, 2 * np.pi)
        c = np.array([r0 * np.cos(ang), r0 * np.sin(ang), rng.uniform(-0.45 * H, 0.45 * H)])
        e1, e2, n = _random_frame(rng)
        # roughness: a few random low-amplitude sinusoids on the crack plane
        waves = [(rng.uniform(4, 14), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi))
                 for _ in range(4)]
        amp = p["crack_roughness"] / 2

        dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
        u = dx * e1[0] + dy * e1[1] + dz * e1[2]
        v = dx * e2[0] + dy * e2[1] + dz * e2[2]
        w = dx * n[0] + dy * n[1] + dz * n[2]
        h = bend * (u ** 2 + v ** 2)
        for k, phi, psi in waves:
            h = h + amp * np.sin(k * (u * np.cos(psi) + v * np.sin(psi)) * np.pi + phi)
        one = (np.abs(w - h) < width_vox * vox / 2) & ((u / a) ** 2 + (v / b) ** 2 <= 1) & inner
        del u, v, w, h, dx, dy, dz
        cracks |= one
        crack_list.append(one)
        meta["cracks"].append({"width_px": width_vox, "a": float(a), "b": float(b),
                               "bend": float(bend), "center": c.tolist(), "normal": n.tolist()})
    mu[cracks] = 0.0
    mu[~obj] = 0.0

    obj_lr = _block_mean3(obj.astype(np.float32), f) > 0.5
    crack_lr = (_block_mean3(cracks.astype(np.float32), f) >= 0.35) & obj_lr
    ignore_lr = ndimage.binary_dilation(_block_mean3(pores.astype(np.float32), f) > 0, iterations=2)
    labels_lr = np.zeros((res, res, res), dtype=np.uint8)
    for i, one in enumerate(crack_list):
        labels_lr[(_block_mean3(one.astype(np.float32), f) >= 0.35) & crack_lr] = i + 1

    return {"mu_hr": mu, "mu": _block_mean3(mu, f).astype(np.float32), "crack": crack_lr,
            "crack_labels": labels_lr, "object": obj_lr, "ignore": ignore_lr, "meta": meta}
