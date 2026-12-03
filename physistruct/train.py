"""Fit an INR to one specimen's sparse-view measurements.

This is per-object optimization: a fresh network is trained on the measured
sinogram of a single specimen, through the differentiable Beer-Lambert
forward model, with optional physics priors. No training dataset is involved.
"""

import math
import time

import numpy as np
import torch

from .ct import detector_coords, ray_points, sample_image
from .losses import (material_loss, mse_loss, phase_weights, poisson_loss, sample_cylinder, sample_disk,
                     sample_outside, sample_outside_cylinder, support_loss, tv_loss)
from .model import INR


def build_model(mcfg, seed, device, in_dim=2):
    return INR(in_dim=in_dim, encoding=mcfg["encoding"], n_freq=mcfg.get("n_freq", 256),
               sigma=mcfg.get("sigma", 10.0), hidden=mcfg["hidden"], layers=mcfg["layers"],
               init_mu=mcfg["init_mu"], seed=seed, grid=mcfg.get("grid")).to(device)


def _ramp(it, iters, start, end):
    a, b = start * iters, end * iters
    return float(min(1.0, max(0.0, (it - a) / max(b - a, 1))))


def _warm_start(model, init_image, iters, lr, device, use_amp):
    """Fit the field to a prior image (e.g. a U-Net estimate) before the physics fit."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(iters):
        q = torch.rand(16384, 2, device=device) * 2 - 1
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred = model(q).float()
        loss = torch.mean((pred - sample_image(init_image, q)) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def fit_inr(p_meas, angles, cfg, I0=None, device=None, monitor=None, writer=None,
            verbose=False, init_image=None):
    """Train an INR on one sinogram.

    p_meas  (V, D) sinogram (2D) or (V, rows, D) projection stack (3D);  angles (V,)
    cfg     dict with "model", "train", "loss" sections (configs/inr_2d.yaml)
    monitor optional callable(model) -> dict of scalars, called every log_every
    writer  optional TensorBoard SummaryWriter
    init_image  optional (res, res) prior image (hybrid mode, 2D): the field is
            warm-started on it and optionally anchored to it (cfg["hybrid"])
    Returns (model, history list of dicts).
    """
    mcfg, tcfg, lcfg = cfg["model"], cfg["train"], cfg["loss"]
    device = device or p_meas.device
    seed = tcfg["seed"]
    torch.manual_seed(seed)
    dim = p_meas.dim()                                  # 2: sinogram, 3: projection stack
    model = build_model(mcfg, seed, device, in_dim=dim)

    if dim == 2:
        V, D = p_meas.shape
        theta = angles[:, None].expand(V, D).reshape(-1)
        t = detector_coords(D, device=device)[None, :].expand(V, D).reshape(-1)
        v_all = None
    else:
        V, Rw, D = p_meas.shape
        theta = angles[:, None, None].expand(V, Rw, D).reshape(-1)
        t = detector_coords(D, device=device)[None, None, :].expand(V, Rw, D).reshape(-1)
        v_all = detector_coords(Rw, device=device)[None, :, None].expand(V, Rw, D).reshape(-1)
    p_all = p_meas.reshape(-1)
    n_rays = p_all.shape[0]

    iters, B, S = tcfg["iters"], tcfg["rays_per_batch"], tcfg["samples_per_ray"]
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=tcfg["lr_min"])
    use_amp = bool(tcfg.get("amp", False)) and device.type == "cuda"
    use_poisson = lcfg["data"] == "poisson" and I0 is not None
    R = lcfg["object_radius"]
    Hh = lcfg.get("object_half_height", 1.0)
    if dim == 2:
        inside = lambda n: sample_disk(n, R, device)  # noqa: E731
        outside = lambda n: sample_outside(n, R, device)  # noqa: E731
    else:
        inside = lambda n: sample_cylinder(n, R, Hh, device)  # noqa: E731
        outside = lambda n: sample_outside_cylinder(n, R, Hh, device)  # noqa: E731
    hcfg = cfg.get("hybrid", {}) if init_image is not None else {}
    w_anchor = float(hcfg.get("w_anchor", 0.0))
    if init_image is not None:
        _warm_start(model, init_image, int(hcfg.get("pre_iters", 500)), tcfg["lr"], device, use_amp)
    need_prior_pts = lcfg["w_tv"] > 0 or lcfg["w_mat"] > 0 or w_anchor > 0
    mat_w = phase_weights(lcfg["phases"], lcfg.get("phase_boundary"))

    history, t0 = [], time.time()
    for it in range(1, iters + 1):
        idx = torch.randint(0, n_rays, (min(B, n_rays),), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pts, ds = ray_points(theta[idx], t[idx], S, jitter=True,
                                 v=None if v_all is None else v_all[idx])
            p_hat = model(pts).float().sum(-1) * ds
            data = poisson_loss(p_hat, p_all[idx], I0) if use_poisson else mse_loss(p_hat, p_all[idx])
            loss = data
            terms = {"data": data}

            if need_prior_pts:
                q = inside(lcfg["prior_points"])
                tv, mu_q = tv_loss(model, q, lcfg["tv_step"])
                if lcfg["w_tv"] > 0:
                    loss = loss + lcfg["w_tv"] * tv
                    terms["tv"] = tv
                w_mat = lcfg["w_mat"] * _ramp(it, iters, *lcfg["mat_ramp"])
                if w_mat > 0:
                    mat = material_loss(mu_q.float(), lcfg["phases"], mat_w)
                    loss = loss + w_mat * mat
                    terms["mat"] = mat
                if w_anchor > 0:
                    anc = torch.mean((mu_q.float() - sample_image(init_image, q)) ** 2)
                    loss = loss + w_anchor * anc
                    terms["anchor"] = anc
            if lcfg["w_sup"] > 0:
                sup = support_loss(model, outside(lcfg["support_points"]))
                loss = loss + lcfg["w_sup"] * sup
                terms["sup"] = sup

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if it % tcfg["log_every"] == 0 or it == iters:
            rec = {"iter": it, "loss": loss.item(), "time_s": round(time.time() - t0, 2),
                   **{k: v.item() for k, v in terms.items()}}
            if monitor is not None:
                model.eval()
                rec.update(monitor(model))
                model.train()
            history.append(rec)
            if writer is not None:
                for k, v in rec.items():
                    if k != "iter":
                        writer.add_scalar(k, v, it)
            if verbose:
                extra = "  ".join(f"{k} {v:.4g}" for k, v in rec.items() if k not in ("iter",))
                print(f"  it {it:5d}  {extra}")
    return model, history
