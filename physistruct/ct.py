"""Parallel-beam X-ray CT: ray geometry, differentiable projector, noise model.

Geometry (2D): a ray is defined by an angle theta and a detector coordinate t.
    direction d = (cos theta, sin theta)
    normal    n = (-sin theta, cos theta)
    points    x(s) = t * n + s * d,   s in [-1, 1]
Projection (line integral): p(theta, t) = integral mu(x(s)) ds.
Measurement (Beer-Lambert + photon noise): I ~ Poisson(I0 * exp(-p)),
    p_meas = -ln(I / I0).

3D (parallel beam rotating about the z axis): a ray additionally has a detector
row coordinate v, and its points are x(s) = (t * n + s * d, v). The volume is
indexed vol[z, y, x].

The same ray_points() is used both for simulating data from the high-resolution
phantom and for rendering projections of a neural field during training, so
the conventions can never drift apart.
"""

import math
from typing import Callable, Optional, Union

import torch
import torch.nn.functional as F

Field = Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]


def make_angles(n_views: int, device=None) -> torch.Tensor:
    """n_views angles evenly spaced over [0, pi)."""
    return torch.arange(n_views, device=device, dtype=torch.float32) * (math.pi / n_views)


def detector_coords(n_det: int, extent: float = 1.0, device=None) -> torch.Tensor:
    """Centers of n_det detector bins spanning [-extent, extent]."""
    i = torch.arange(n_det, device=device, dtype=torch.float32)
    return -extent + (2.0 * i + 1.0) * extent / n_det


def ray_points(theta: torch.Tensor, t: torch.Tensor, n_samples: int,
               jitter: bool = False, generator: Optional[torch.Generator] = None,
               v: Optional[torch.Tensor] = None):
    """Sample points along rays.

    theta, t: (R,) tensors; v: optional (R,) detector rows for 3D.
    Returns pts (R, S, 2) as (x, y), or (R, S, 3) as (x, y, z), and step ds.
    With jitter=True each ray gets an independent stratified offset, which
    gives an unbiased estimate of the line integral during training.
    """
    ds = 2.0 / n_samples
    s = -1.0 + (torch.arange(n_samples, device=theta.device, dtype=torch.float32) + 0.5) * ds
    s = s.expand(theta.shape[0], n_samples)
    if jitter:
        s = s + (torch.rand(s.shape, device=theta.device, generator=generator) - 0.5) * ds
    c, sn = torch.cos(theta)[:, None], torch.sin(theta)[:, None]
    x = -t[:, None] * sn + s * c
    y = t[:, None] * c + s * sn
    if v is None:
        return torch.stack([x, y], dim=-1), ds
    return torch.stack([x, y, v[:, None].expand_as(x)], dim=-1), ds


def sample_image(img: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup of a (H, W) image at (..., 2) points in [-1, 1]^2.

    Pixel (i, j) has its center at (-1 + (2j+1)/W, -1 + (2i+1)/H), matching
    grid_sample with align_corners=False. Outside the domain the value is 0.
    """
    shape = pts.shape[:-1]
    if img.dim() == 3:                                   # volume (D, H, W), pts (x, y, z)
        out = F.grid_sample(img[None, None], pts.reshape(1, -1, 1, 1, 3),
                            mode="bilinear", padding_mode="zeros", align_corners=False)
    else:
        out = F.grid_sample(img[None, None], pts.reshape(1, -1, 1, 2),
                            mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(shape)


def _evaluate(field: Field, pts: torch.Tensor) -> torch.Tensor:
    if callable(field) and not isinstance(field, torch.Tensor):
        return field(pts).reshape(pts.shape[:-1])
    return sample_image(field, pts)


def project_rays(field: Field, theta: torch.Tensor, t: torch.Tensor, n_samples: int,
                 jitter: bool = False, v: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Line integrals of `field` along the given rays -> (R,)."""
    pts, ds = ray_points(theta, t, n_samples, jitter=jitter, v=v)
    return _evaluate(field, pts).sum(dim=-1) * ds


def forward_project(field: Field, angles: torch.Tensor, n_det: int, n_samples: int,
                    sub_rays: int = 1, extent: float = 1.0,
                    max_points: int = 8_000_000) -> torch.Tensor:
    """Full sinogram (n_views, n_det) of an image tensor or a callable field.

    sub_rays > 1 averages several parallel rays inside each detector bin,
    modelling a detector element of finite width (used for data simulation).
    Differentiable with respect to the field.
    """
    device = angles.device
    tau = 2.0 * extent / n_det
    t = detector_coords(n_det, extent, device)
    offs = ((torch.arange(sub_rays, device=device, dtype=torch.float32) + 0.5) / sub_rays - 0.5) * tau
    th_all = angles[:, None, None].expand(-1, n_det, sub_rays).reshape(-1)
    t_all = (t[None, :, None] + offs[None, None, :]).expand(angles.shape[0], -1, -1).reshape(-1)

    chunk = max(1, max_points // n_samples)
    out = [project_rays(field, th_all[i:i + chunk], t_all[i:i + chunk], n_samples)
           for i in range(0, th_all.shape[0], chunk)]
    return torch.cat(out).reshape(angles.shape[0], n_det, sub_rays).mean(dim=-1)


def forward_project_3d(field: Field, angles: torch.Tensor, n_det: int, n_rows: int,
                       n_samples: int, sub_rays: int = 1, extent: float = 1.0,
                       max_points: int = 16_000_000) -> torch.Tensor:
    """Full 3D projection data (n_views, n_rows, n_det) of a volume or callable
    field; rows span z in [-extent, extent]. sub_rays^2 rays per detector pixel."""
    device = angles.device
    V = angles.shape[0]
    tau_u, tau_v = 2.0 * extent / n_det, 2.0 * extent / n_rows
    u = detector_coords(n_det, extent, device)
    w = detector_coords(n_rows, extent, device)
    o = (torch.arange(sub_rays, device=device, dtype=torch.float32) + 0.5) / sub_rays - 0.5
    # (V, rows, det, su, sv) grids of ray parameters
    th = angles[:, None, None, None, None].expand(V, n_rows, n_det, sub_rays, sub_rays)
    tt = (u[None, None, :, None, None] + o[None, None, None, :, None] * tau_u).expand_as(th)
    vv = (w[None, :, None, None, None] + o[None, None, None, None, :] * tau_v).expand_as(th)
    th, tt, vv = th.reshape(-1), tt.reshape(-1), vv.reshape(-1)
    chunk = max(1, max_points // n_samples)
    out = [project_rays(field, th[i:i + chunk], tt[i:i + chunk], n_samples, v=vv[i:i + chunk])
           for i in range(0, th.shape[0], chunk)]
    return torch.cat(out).reshape(V, n_rows, n_det, sub_rays * sub_rays).mean(dim=-1)


def add_poisson_noise(p: torch.Tensor, I0: Optional[float], seed: int = 0):
    """Beer-Lambert photon counting. Returns (p_meas, counts or None)."""
    if I0 is None:
        return p.clone(), None
    g = torch.Generator(device=p.device).manual_seed(int(seed))
    counts = torch.poisson(I0 * torch.exp(-p), generator=g)
    p_meas = -torch.log(counts.clamp(min=1.0) / I0)
    return p_meas, counts
