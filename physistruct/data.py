"""Loading saved phantoms and producing (noisy) sparse-view measurements."""

import json
from pathlib import Path

import numpy as np
import torch

from .ct import add_poisson_noise, make_angles
from .utils import PROJECT_ROOT


def sample_path(cfg, split, seed) -> Path:
    return PROJECT_ROOT / cfg["data"]["root"] / split / f"phantom_{seed}.npz"


def load_sample(cfg, split, seed) -> dict:
    z = np.load(sample_path(cfg, split, seed), allow_pickle=False)
    s = {k: z[k] for k in z.files if k != "meta"}
    s["meta"] = json.loads(str(z["meta"]))
    return s


def noise_seed(phantom_seed, n_views, I0) -> int:
    """Deterministic noise realization per (phantom, views, dose)."""
    return int(phantom_seed) * 1_000_003 + int(n_views) * 101 + (0 if I0 is None else int(np.log10(I0)))


def get_measurement(sample, n_views, I0, device):
    """Return (p_meas (V, D) tensor, angles (V,) tensor) for one setting."""
    p_clean = torch.from_numpy(sample[f"sino_{n_views}"]).to(device)
    angles = make_angles(n_views, device)
    p_meas, _ = add_poisson_noise(p_clean, I0, noise_seed(sample["meta"]["seed"], n_views, I0))
    return p_meas, angles
