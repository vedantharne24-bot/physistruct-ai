"""Loss terms: measurement fidelity and physics-based priors.

  mse_loss       squared error on projections (simple data term, ablation)
  poisson_loss   Poisson deviance of photon counts under Beer-Lambert,
                 I_hat = I0 exp(-p_hat). Rays with more transmitted photons
                 are weighted more, exactly as photon statistics dictate.
  tv_loss        total variation |grad mu|_1: materials are piecewise
                 homogeneous; L1 keeps sharp crack edges
  material_loss  mu should take one of the known phase values
                 (air, matrix, inclusion)
  support_loss   mu = 0 outside the specimen (air)
"""

import math

import torch


def mse_loss(p_hat, p_meas):
    return torch.mean((p_hat - p_meas) ** 2)


def poisson_loss(p_hat, p_meas, I0):
    """Poisson deviance per ray, normalized by I0; minimum 0 at p_hat = p_meas.

    With t = I / I0 = exp(-p_meas):  e^{-p_hat} + t p_hat - t + t ln t.
    Scaled by 2 so that for small residuals it matches e^{-p} (p_hat - p)^2.
    """
    t = torch.exp(-p_meas).clamp(min=1.0 / I0 if I0 else 1e-8)
    return 2.0 * torch.mean(torch.exp(-p_hat) + t * p_hat - t + t * torch.log(t))


def sample_disk(n, radius, device, dim=2):
    """Uniform random points inside a disk (2D) of the given radius."""
    r = radius * torch.sqrt(torch.rand(n, device=device))
    a = 2 * math.pi * torch.rand(n, device=device)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)


def sample_outside(n, radius, device):
    """Uniform random points in [-1, 1]^2 outside the given radius."""
    pts = torch.rand(4 * n, 2, device=device) * 2 - 1
    pts = pts[(pts ** 2).sum(-1) > radius ** 2]
    return pts[:n]


def sample_cylinder(n, radius, half_height, device):
    """Uniform random points inside a z-axis cylinder."""
    xy = sample_disk(n, radius, device)
    z = (torch.rand(n, 1, device=device) * 2 - 1) * half_height
    return torch.cat([xy, z], -1)


def sample_outside_cylinder(n, radius, half_height, device):
    """Uniform random points in [-1, 1]^3 outside the cylinder."""
    pts = torch.rand(4 * n, 3, device=device) * 2 - 1
    out = ((pts[:, :2] ** 2).sum(-1) > radius ** 2) | (pts[:, 2].abs() > half_height)
    return pts[out][:n]


def tv_loss(model, pts, h):
    """Anisotropic TV by forward differences with step h (one pixel/voxel):
    mean(sum over axes of |mu(x + h e_axis) - mu(x)|) / h, in 2D or 3D.
    Returns (tv, mu(pts)) so mu can be reused by other priors."""
    d = pts.shape[-1]
    eye = torch.eye(d, device=pts.device)
    mu = model(torch.cat([pts] + [pts + h * eye[i] for i in range(d)]))
    parts = mu.chunk(d + 1)
    tv = sum((parts[i + 1] - parts[0]).abs() for i in range(d)).mean() / h
    return tv, parts[0]


def phase_weights(phases, boundary=None):
    """Per-phase weights for material_loss.

    With weights w_k the loss is min_k w_k (mu - mu_k)^2, so the decision
    boundary between air (mu_0 = 0) and matrix (mu_1) moves from mu_1 / 2 to
    `boundary`. A boundary above mu_1 / 2 tolerates partial-volume voxels of
    thin cracks (which reconstruct as shallow dips) instead of snapping them
    back to matrix: w_air = ((mu_1 - b) / b)^2, all other weights 1.
    """
    w = [1.0] * len(phases)
    if boundary is not None:
        w[0] = ((phases[1] - boundary) / boundary) ** 2
    return w


def material_loss(mu, phases, weights=None):
    """mean over points of min_k w_k (mu - mu_k)^2."""
    ph = torch.as_tensor(phases, device=mu.device, dtype=mu.dtype)
    d = (mu[:, None] - ph[None, :]) ** 2
    if weights is not None:
        d = d * torch.as_tensor(weights, device=mu.device, dtype=mu.dtype)[None, :]
    return d.min(dim=1).values.mean()


def support_loss(model, pts):
    return torch.mean(model(pts) ** 2)
