"""Classical CT reconstruction baselines in our own geometry.

  fbp       filtered back-projection (Ram-Lak kernel with optional window)
  sirt      simultaneous iterative reconstruction; with n_subsets > 1 it is
            the ordered-subsets variant, and n_subsets = n_views gives SART
  sirt_tv   SIRT/SART followed by total-variation denoising

All methods use physistruct.ct, so they share conventions with the simulator.
"""

import math

import numpy as np
import torch
from skimage.restoration import denoise_tv_chambolle

from .ct import detector_coords, forward_project


def _filter_kernel(n_det: int, tau: float, window: str, device) -> torch.Tensor:
    P = 1 << math.ceil(math.log2(2 * n_det))
    n = torch.arange(P, device=device)
    n = torch.where(n < P // 2, n, n - P).double()
    h = torch.zeros(P, dtype=torch.float64, device=device)
    h[n == 0] = 1.0 / (4 * tau ** 2)
    odd = (n.abs() % 2) == 1
    h[odd] = -1.0 / (n[odd] * math.pi * tau) ** 2
    H = torch.fft.fft(h).real
    freq = torch.fft.fftfreq(P, device=device).double()      # cycles/sample in [-0.5, 0.5)
    if window == "ramp":
        w = torch.ones_like(freq)
    elif window == "shepp-logan":
        w = torch.sinc(freq)
    elif window == "cosine":
        w = torch.cos(math.pi * freq)
    elif window == "hann":
        w = 0.5 * (1 + torch.cos(2 * math.pi * freq))
    else:
        raise ValueError(f"unknown filter window: {window}")
    return (H * w).float(), P


def fbp(sino: torch.Tensor, angles: torch.Tensor, res: int, window: str = "ramp",
        extent: float = 1.0) -> torch.Tensor:
    """Filtered back-projection of a (n_views, n_det) sinogram -> (res, res),
    or of a batch (B, n_views, n_det) -> (B, res, res)."""
    device = sino.device
    V, D = sino.shape[-2:]
    tau = 2.0 * extent / D
    H, P = _filter_kernel(D, tau, window, device)
    q = torch.fft.ifft(torch.fft.fft(sino, n=P, dim=-1) * H, dim=-1).real[..., :D] * tau

    c = -1.0 + (2.0 * torch.arange(res, device=device, dtype=torch.float32) + 1.0) / res
    Y, X = torch.meshgrid(c, c, indexing="ij")
    img = torch.zeros(sino.shape[:-2] + (res, res), device=device)
    for k in range(V):
        t = -X * torch.sin(angles[k]) + Y * torch.cos(angles[k])
        idx = (t + extent) / tau - 0.5
        i0 = idx.floor().long()
        w = idx - i0
        valid0 = (i0 >= 0) & (i0 < D)
        valid1 = (i0 + 1 >= 0) & (i0 + 1 < D)
        qk = q[..., k, :]                                 # (D,) or (B, D)
        v0 = torch.where(valid0, qk[..., i0.clamp(0, D - 1)], torch.zeros_like(w))
        v1 = torch.where(valid1, qk[..., (i0 + 1).clamp(0, D - 1)], torch.zeros_like(w))
        img += (1 - w) * v0 + w * v1
    return img * (math.pi / V)


class GridProjector:
    """Linear operator A: image (res, res) -> sinogram rows for given angles,
    with the adjoint obtained exactly through autograd."""

    def __init__(self, angles, n_det, res, n_samples=None, extent=1.0):
        self.angles, self.n_det, self.res, self.extent = angles, n_det, res, extent
        self.n_samples = n_samples or 2 * res

    def A(self, x, views=None):
        ang = self.angles if views is None else self.angles[views]
        return forward_project(x, ang, self.n_det, self.n_samples, extent=self.extent)

    def AT(self, r, views=None):
        x = torch.zeros(self.res, self.res, device=r.device, requires_grad=True)
        (self.A(x, views) * r).sum().backward()
        return x.grad.detach()


def sirt(sino, angles, res, n_iter=20, n_subsets=1, relax=1.0, nonneg=True,
         support_radius=None, extent=1.0, checkpoints=None):
    """SIRT (n_subsets=1), OS-SIRT, or SART (n_subsets=n_views).

    n_iter counts full passes over all views. If `checkpoints` is a list of
    pass numbers, returns {pass: image} for each of them instead of one image
    (used to tune the number of passes in a single run).
    """
    device = sino.device
    V, D = sino.shape
    op = GridProjector(angles, D, res, extent=extent)
    subsets = [torch.arange(s, V, n_subsets, device=device) for s in range(n_subsets)]
    ones_img = torch.ones(res, res, device=device)
    row = [op.A(ones_img, v).clamp(min=1e-6) for v in subsets]
    col = [op.AT(torch.ones(len(v), D, device=device), v).clamp(min=1e-6) for v in subsets]

    support = None
    if support_radius is not None:
        c = -1.0 + (2.0 * torch.arange(res, device=device) + 1.0) / res
        Y, X = torch.meshgrid(c, c, indexing="ij")
        support = (X ** 2 + Y ** 2) < support_radius ** 2

    x = torch.zeros(res, res, device=device)
    saved = {}
    n_total = max(checkpoints) if checkpoints else n_iter
    for it in range(1, n_total + 1):
        for v, R_, C_ in zip(subsets, row, col):
            with torch.no_grad():
                resid = (sino[v] - op.A(x, v)) / R_
            x = x + relax * op.AT(resid, v) / C_
            if nonneg:
                x = x.clamp(min=0)
            if support is not None:
                x = x * support
        if checkpoints and it in checkpoints:
            saved[it] = x.clone()
    return saved if checkpoints else x


def slicewise(method, proj, angles, res, **kw):
    """Apply a 2D method to every detector row of a 3D parallel-beam projection
    stack (V, rows, D) -> volume (rows, res, res). Exact for parallel beams,
    where each z-slice is an independent 2D problem. Requires rows == res."""
    return torch.stack([method(proj[:, r], angles, res, **kw) for r in range(proj.shape[1])])


def tv_denoise(x: torch.Tensor, tv_weight: float) -> torch.Tensor:
    den = denoise_tv_chambolle(x.cpu().numpy().astype(np.float64), weight=tv_weight)
    return torch.from_numpy(den.astype(np.float32)).to(x.device)


def sirt_tv(sino, angles, res, n_iter=20, n_subsets=1, tv_weight=0.05, **kw):
    return tv_denoise(sirt(sino, angles, res, n_iter=n_iter, n_subsets=n_subsets, **kw), tv_weight)
