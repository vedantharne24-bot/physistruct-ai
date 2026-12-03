"""Physics and geometry checks for the CT simulator (Gate 2)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.ct import (add_poisson_noise, detector_coords, forward_project,  # noqa: E402
                            make_angles)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def disk_image(res, radius, cx=0.0, cy=0.0):
    c = -1.0 + (2.0 * torch.arange(res, device=DEV) + 1.0) / res
    Y, X = torch.meshgrid(c, c, indexing="ij")
    return (((X - cx) ** 2 + (Y - cy) ** 2) < radius ** 2).float()


def test_disk_chord_length_analytic_field():
    """A unit-density disk projects to its chord length 2*sqrt(R^2 - t^2)."""
    R = 0.6
    field = lambda p: ((p ** 2).sum(-1) < R ** 2).float()  # noqa: E731
    angles = make_angles(7, DEV)
    sino = forward_project(field, angles, n_det=128, n_samples=4096)
    t = detector_coords(128, device=DEV)
    expected = 2 * torch.sqrt((R ** 2 - t ** 2).clamp(min=0))
    assert torch.allclose(sino, expected.expand_as(sino), atol=2e-3)


def test_disk_chord_length_image_field():
    """Same check through bilinear image sampling at high resolution."""
    R = 0.6
    img = disk_image(1024, R)
    sino = forward_project(img, make_angles(5, DEV), n_det=128, n_samples=2048)
    t = detector_coords(128, device=DEV)
    expected = 2 * torch.sqrt((R ** 2 - t ** 2).clamp(min=0))
    inner = t.abs() < 0.55                               # away from the tangent rays
    rel = ((sino[:, inner] - expected[inner]).abs() / expected[inner]).max()
    assert rel < 5e-3


def test_off_center_disk_moves_with_angle():
    """An off-center disk at (0.3, 0) projects to t = -0.3 sin(theta)."""
    img = disk_image(512, 0.1, cx=0.3, cy=0.0)
    angles = torch.tensor([0.0, math.pi / 2], device=DEV)
    sino = forward_project(img, angles, n_det=256, n_samples=1024)
    t = detector_coords(256, device=DEV)
    centers = (sino * t).sum(1) / sino.sum(1)
    assert abs(centers[0].item() - 0.0) < 0.01
    assert abs(centers[1].item() - (-0.3)) < 0.01


def test_opposite_views_are_mirrored():
    """p(theta + pi, t) == p(theta, -t) for any object."""
    g = torch.Generator(device="cpu").manual_seed(0)
    img = torch.nn.functional.avg_pool2d(torch.rand(1, 1, 256, 256, generator=g), 9, 1, 4)[0, 0].to(DEV)
    img = img * disk_image(256, 0.9)
    angles = torch.tensor([0.4, 0.4 + math.pi], device=DEV)
    sino = forward_project(img, angles, n_det=200, n_samples=1024)
    assert torch.allclose(sino[0], sino[1].flip(0), atol=1e-4)


def test_noise_model():
    p = torch.full((64, 256), 1.0, device=DEV)
    clean, counts = add_poisson_noise(p, None)
    assert counts is None and torch.equal(clean, p)
    low, _ = add_poisson_noise(p, 1e3, seed=1)
    high, _ = add_poisson_noise(p, 1e5, seed=1)
    assert low.var() > 10 * high.var()
    assert abs(high.mean().item() - 1.0) < 0.01          # unbiased at high dose
    again, _ = add_poisson_noise(p, 1e3, seed=1)
    assert torch.equal(low, again)                       # reproducible


def test_projector_is_linear():
    g = torch.Generator(device="cpu").manual_seed(1)
    a = torch.rand(64, 64, generator=g).to(DEV)
    b = torch.rand(64, 64, generator=g).to(DEV)
    ang = make_angles(6, DEV)
    P = lambda x: forward_project(x, ang, 64, 128)  # noqa: E731
    assert torch.allclose(P(2 * a + 3 * b), 2 * P(a) + 3 * P(b), atol=1e-4)


# ---------------------------------------------------------------- 3D geometry
from physistruct.ct import forward_project_3d  # noqa: E402


def test_sphere_chord_length_3d():
    """A unit-density sphere projects to 2*sqrt(R^2 - t^2 - v^2) for every angle."""
    R = 0.5
    field = lambda p: ((p ** 2).sum(-1) < R ** 2).float()  # noqa: E731
    proj = forward_project_3d(field, make_angles(3, DEV), n_det=32, n_rows=32, n_samples=2048)
    u = detector_coords(32, device=DEV)
    T, Vv = torch.meshgrid(u, u, indexing="xy")          # (rows, det): T varies along det
    expected = 2 * torch.sqrt((R ** 2 - T ** 2 - Vv ** 2).clamp(min=0))
    assert torch.allclose(proj, expected.expand_as(proj), atol=3e-3)


def test_z_offset_maps_to_detector_row():
    """A small ball at z = 0.3 appears centered on detector row v = 0.3."""
    c = -1.0 + (2.0 * torch.arange(96, device=DEV) + 1.0) / 96
    Z, Y, X = torch.meshgrid(c, c, c, indexing="ij")
    vol = ((X ** 2 + Y ** 2 + (Z - 0.3) ** 2) < 0.1 ** 2).float()
    proj = forward_project_3d(vol, make_angles(2, DEV), n_det=64, n_rows=64, n_samples=256)
    v = detector_coords(64, device=DEV)
    row_profile = proj.sum(dim=2)                        # (views, rows)
    centers = (row_profile * v).sum(1) / row_profile.sum(1)
    assert torch.allclose(centers, torch.full_like(centers, 0.3), atol=0.01)


def test_3d_matches_2d_for_z_invariant_object():
    """For an object constant along z, every detector row equals the 2D sinogram."""
    g = torch.Generator(device="cpu").manual_seed(2)
    img = torch.nn.functional.avg_pool2d(torch.rand(1, 1, 128, 128, generator=g), 7, 1, 3)[0, 0].to(DEV)
    img = img * disk_image(128, 0.9)
    vol = img[None].expand(16, -1, -1).contiguous()
    ang = make_angles(4, DEV)
    p2 = forward_project(img, ang, n_det=64, n_samples=256)
    p3 = forward_project_3d(vol, ang, n_det=64, n_rows=8, n_samples=256)
    inner = p3[:, 2:6]                                   # rows away from the top/bottom faces
    assert torch.allclose(inner, p2[:, None, :].expand_as(inner), atol=1e-4)
