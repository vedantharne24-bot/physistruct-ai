"""Implicit neural representation of the attenuation field mu(x).

    x in [-1, 1]^d  ->  encoding  ->  MLP  ->  Softplus  ->  mu(x) >= 0

Encodings:
  fourier  Gaussian random Fourier features [sin(2 pi B x), cos(2 pi B x)],
           B ~ N(0, sigma^2); sigma sets the finest detail the network can
           represent (spectral bias of plain MLPs otherwise blurs thin cracks)
  none     raw coordinates (for the encoding ablation)
  siren    no encoding; sine activations (Sitzmann et al. 2020)

The Softplus output makes non-negative attenuation a hard architectural
constraint rather than a penalty.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierFeatures(nn.Module):
    def __init__(self, in_dim: int, n_freq: int, sigma: float, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(in_dim, n_freq, generator=g) * sigma)
        self.out_dim = 2 * n_freq

    def forward(self, x):
        z = 2 * math.pi * x @ self.B
        return torch.cat([torch.sin(z), torch.cos(z)], dim=-1)


class MultiResGrid(nn.Module):
    """Multi-resolution dense feature grids (Instant-NGP style, without hashing:
    at our resolutions dense grids fit in memory in 2D and 3D). Level l has
    resolution base_res * growth^l; features are (bi/tri)linearly interpolated
    and concatenated."""

    def __init__(self, in_dim=2, n_levels=8, n_features=2, base_res=16, max_res=512,
                 init_scale=1e-4, seed=0):
        super().__init__()
        assert in_dim in (2, 3)
        self.in_dim = in_dim
        g = torch.Generator().manual_seed(seed)
        growth = (max_res / base_res) ** (1 / max(n_levels - 1, 1))
        self.res = [int(round(base_res * growth ** l)) for l in range(n_levels)]
        self.grids = nn.ParameterList([
            nn.Parameter((torch.rand(1, n_features, *([r] * in_dim), generator=g) * 2 - 1)
                         * init_scale)
            for r in self.res])
        self.out_dim = n_levels * n_features

    def forward(self, x):
        if self.in_dim == 2:
            pts = x.reshape(1, -1, 1, 2)
            feats = [F.grid_sample(gr, pts, mode="bilinear", padding_mode="border",
                                   align_corners=True)[0, :, :, 0].t() for gr in self.grids]
        else:
            pts = x.reshape(1, -1, 1, 1, 3)
            feats = [F.grid_sample(gr, pts, mode="bilinear", padding_mode="border",
                                   align_corners=True)[0, :, :, 0, 0].t() for gr in self.grids]
        return torch.cat(feats, dim=-1)


class SineLayer(nn.Module):
    def __init__(self, i, o, omega0=30.0, first=False):
        super().__init__()
        self.omega0, self.linear = omega0, nn.Linear(i, o)
        bound = 1 / i if first else math.sqrt(6 / i) / omega0
        nn.init.uniform_(self.linear.weight, -bound, bound)

    def forward(self, x):
        return torch.sin(self.omega0 * self.linear(x))


def _softplus_inv(y: float) -> float:
    return math.log(math.expm1(y))


class INR(nn.Module):
    def __init__(self, in_dim=2, encoding="fourier", n_freq=256, sigma=10.0, hidden=256,
                 layers=4, init_mu=0.5, omega0=30.0, seed=0, grid=None):
        super().__init__()
        self.encoding_name = encoding
        if encoding == "fourier":
            self.enc = FourierFeatures(in_dim, n_freq, sigma, seed)
            d = self.enc.out_dim
        elif encoding == "grid":
            self.enc = MultiResGrid(in_dim, seed=seed, **(grid or {}))
            d = self.enc.out_dim
        else:
            self.enc = nn.Identity()
            d = in_dim

        if encoding == "siren":
            blocks = [SineLayer(d, hidden, omega0, first=True)]
            blocks += [SineLayer(hidden, hidden, omega0) for _ in range(layers - 1)]
        else:
            blocks = []
            for i in range(layers):
                blocks += [nn.Linear(d if i == 0 else hidden, hidden), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, 1)
        if encoding == "siren":
            bound = math.sqrt(6 / hidden) / omega0
            nn.init.uniform_(self.head.weight, -bound, bound)
        nn.init.constant_(self.head.bias, _softplus_inv(init_mu))

    def forward(self, x):
        """x: (..., in_dim) -> mu: (...,)"""
        shape = x.shape[:-1]
        h = self.enc(x.reshape(-1, x.shape[-1]).float())       # encoding in fp32
        h = self.body(h)
        mu = F.softplus(self.head(h).float())
        return mu.reshape(shape)

    @torch.no_grad()
    def render(self, res: int, supersample: int = 2, chunk: int = 262_144) -> torch.Tensor:
        """Evaluate on a res x res grid, averaging supersample^2 points per pixel
        (matches the area-averaged ground truth)."""
        dev = next(self.parameters()).device
        n = res * supersample
        c = -1.0 + (2.0 * torch.arange(n, device=dev, dtype=torch.float32) + 1.0) / n
        Y, X = torch.meshgrid(c, c, indexing="ij")
        pts = torch.stack([X, Y], -1).reshape(-1, 2)
        out = torch.cat([self(pts[i:i + chunk]) for i in range(0, pts.shape[0], chunk)])
        out = out.reshape(n, n)
        if supersample > 1:
            out = F.avg_pool2d(out[None, None], supersample)[0, 0]
        return out

    @torch.no_grad()
    def render3d(self, res: int, supersample: int = 1, chunk: int = 1_048_576) -> torch.Tensor:
        """Evaluate on a res^3 grid indexed [z, y, x]."""
        dev = next(self.parameters()).device
        n = res * supersample
        c = -1.0 + (2.0 * torch.arange(n, device=dev, dtype=torch.float32) + 1.0) / n
        out = torch.empty(n, n, n, device=dev)
        Y, X = torch.meshgrid(c, c, indexing="ij")
        plane = torch.stack([X, Y], -1).reshape(-1, 2)
        for k in range(n):                              # one z-slice at a time
            pts = torch.cat([plane, c[k].expand(plane.shape[0], 1)], -1)
            out[k] = torch.cat([self(pts[i:i + chunk])
                                for i in range(0, pts.shape[0], chunk)]).reshape(n, n)
        if supersample > 1:
            out = F.avg_pool3d(out[None, None], supersample)[0, 0]
        return out
