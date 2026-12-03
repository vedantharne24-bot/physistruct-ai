"""End-to-end checks: phantom generation and classical reconstruction (Gate 3)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.baselines import fbp, sirt  # noqa: E402
from physistruct.ct import forward_project, make_angles  # noqa: E402
from physistruct.metrics import evaluate, psnr  # noqa: E402
from physistruct.phantoms import generate_phantom_2d  # noqa: E402
from physistruct.utils import load_config  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CFG = load_config("configs/default_2d.yaml")


@pytest.fixture(scope="module")
def phantom():
    return generate_phantom_2d(1, CFG)


def simulate(ph, V):
    ct = CFG["ct"]
    with torch.no_grad():
        return forward_project(torch.from_numpy(ph["mu_hr"]).to(DEV), make_angles(V, DEV),
                               ct["n_det"], ct["sim_samples"], sub_rays=ct["sim_sub_rays"])


def test_phantom_is_reproducible_and_sane(phantom):
    again = generate_phantom_2d(1, CFG)
    assert np.array_equal(phantom["mu_hr"], again["mu_hr"])
    res = CFG["data"]["recon_res"]
    assert phantom["mu"].shape == (res, res)
    assert phantom["crack"].sum() > 20                   # at least one visible crack
    assert not (phantom["crack"] & ~phantom["object"]).any()
    assert phantom["mu"][phantom["crack"]].mean() < 0.5  # cracks are low-attenuation


def test_gate3_fbp_full_view(phantom):
    """Gate 3: FBP at 180 noiseless views must reach PSNR > 30 dB."""
    res = CFG["data"]["recon_res"]
    rec = fbp(simulate(phantom, 180), make_angles(180, DEV), res).cpu().numpy()
    score = psnr(rec, phantom["mu"], phantom["object"])
    print(f"FBP 180 views PSNR = {score:.2f} dB")
    assert score > 30


def test_sparse_views_hurt_fbp(phantom):
    res = CFG["data"]["recon_res"]
    full = fbp(simulate(phantom, 180), make_angles(180, DEV), res).cpu().numpy()
    sparse = fbp(simulate(phantom, 16), make_angles(16, DEV), res).cpu().numpy()
    assert psnr(sparse, phantom["mu"], phantom["object"]) < psnr(full, phantom["mu"], phantom["object"]) - 5


def test_sirt_runs_and_improves_on_fbp_at_sparse_views(phantom):
    res = CFG["data"]["recon_res"]
    sino, ang = simulate(phantom, 16), make_angles(16, DEV)
    f = fbp(sino, ang, res).cpu().numpy()
    s = sirt(sino, ang, res, n_iter=10, n_subsets=16, support_radius=0.9).cpu().numpy()
    assert psnr(s, phantom["mu"], phantom["object"]) > psnr(f, phantom["mu"], phantom["object"])
    m, _ = evaluate(s, phantom, CFG["eval"])
    assert 0.0 <= m["dice_tol"] <= 1.0
