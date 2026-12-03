"""Checks for the INR model and the physics loss terms."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.losses import (material_loss, phase_weights, poisson_loss,  # noqa: E402
                                sample_cylinder, sample_outside_cylinder, tv_loss)
from physistruct.model import INR  # noqa: E402


def test_poisson_loss_is_zero_at_the_measurement_and_positive_elsewhere():
    p = torch.linspace(0.1, 2.0, 50)
    assert poisson_loss(p, p, 1e4).abs() < 1e-6
    assert poisson_loss(p + 0.05, p, 1e4) > 0
    assert poisson_loss(p - 0.05, p, 1e4) > 0


def test_poisson_loss_weights_bright_rays_more():
    """Same residual costs more on a short (bright) ray than a long (dark) one."""
    short, long_ = torch.tensor([0.2]), torch.tensor([2.0])
    assert poisson_loss(short + 0.1, short, 1e4) > poisson_loss(long_ + 0.1, long_, 1e4)


def test_tv_of_a_linear_ramp_equals_its_slope():
    class Ramp(torch.nn.Module):
        def forward(self, x):
            return 3.0 * x[..., 0] - 2.0 * x[..., 1]
    pts = torch.rand(1000, 2) * 0.5
    tv, mu = tv_loss(Ramp(), pts, h=0.01)
    assert abs(tv.item() - 5.0) < 1e-3                  # |3| + |-2|
    assert mu.shape == (1000,)


def test_phase_boundary_moves_the_air_matrix_decision():
    phases = [0.0, 1.0, 1.5]
    mu = torch.tensor([0.6])
    # default boundary 0.5: 0.6 is closer to matrix, cost (1 - 0.6)^2
    assert abs(material_loss(mu, phases).item() - 0.16) < 1e-6
    w = phase_weights(phases, 0.7)
    # with boundary 0.7, mu = 0.6 is assigned to air: loss equals w_air * 0.6^2
    assert abs(material_loss(mu, phases, w).item() - w[0] * 0.36) < 1e-6
    # and exactly at the boundary both phases cost the same
    b = torch.tensor([0.7])
    assert abs(w[0] * 0.49 - 0.09) < 1e-6
    assert abs(material_loss(b, phases, w).item() - 0.09) < 1e-6


def test_cylinder_samplers():
    inside = sample_cylinder(5000, 0.9, 0.85, "cpu")
    assert ((inside[:, :2] ** 2).sum(1) < 0.81 + 1e-6).all() and (inside[:, 2].abs() <= 0.85).all()
    out = sample_outside_cylinder(5000, 0.9, 0.85, "cpu")
    assert (((out[:, :2] ** 2).sum(1) > 0.81) | (out[:, 2].abs() > 0.85)).all()


def test_inr_is_nonnegative_in_2d_and_3d():
    for d in (2, 3):
        cfg = {"n_levels": 4, "base_res": 8, "max_res": 32}
        m = INR(in_dim=d, encoding="grid", hidden=32, layers=2, grid=cfg)
        x = torch.rand(256, d) * 2 - 1
        y = m(x)
        assert y.shape == (256,) and (y >= 0).all()
    img = INR(in_dim=2, encoding="grid", hidden=16, layers=1,
              grid={"n_levels": 2, "base_res": 8, "max_res": 16}).render(32)
    vol = INR(in_dim=3, encoding="grid", hidden=16, layers=1,
              grid={"n_levels": 2, "base_res": 8, "max_res": 16}).render3d(16)
    assert img.shape == (32, 32) and vol.shape == (16, 16, 16)
