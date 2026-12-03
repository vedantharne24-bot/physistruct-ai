"""Shared helpers to fit + evaluate one INR reconstruction (used by the scripts)."""

import copy
import time

import numpy as np
import yaml

from .data import get_measurement, load_sample
from .metrics import evaluate, psnr
from .train import fit_inr
from .utils import ensure_dir, git_hash, save_json, set_seed


def apply_overrides(cfg, items):
    """Apply "section.key=value" overrides (value parsed as YAML, numbers as floats)."""
    cfg = copy.deepcopy(cfg)
    for item in items or []:
        key, val = item.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for k in path:
            node = node[k]
        parsed = yaml.safe_load(val)
        if isinstance(parsed, str):          # YAML 1.1 reads "1e-5" as a string
            try:
                parsed = float(parsed)
            except ValueError:
                pass
        node[last] = parsed
    return cfg


def parse_i0(v):
    return None if v is None or str(v).lower() in ("none", "inf", "null") else float(v)


def run_one(cfg, data_cfg, split, seed, views, I0, device, out_dir=None, threshold=None,
            verbose=False, writer=None, sample=None):
    """Fit and evaluate one reconstruction.

    Returns (metrics, mu, pred_crack, history, sample).
    """
    sample = sample or load_sample(data_cfg, split, seed)
    p, ang = get_measurement(sample, views, I0, device)
    res = data_cfg["data"]["recon_res"]

    def monitor(model):
        mu = model.render(res, supersample=1).cpu().numpy()
        return {"psnr": psnr(mu, sample["mu"], sample["object"])}

    set_seed(cfg["train"]["seed"])
    t0 = time.time()
    init = None
    if cfg.get("hybrid"):                                  # learned prior -> physics refinement
        from .unet import unet_predict
        init, _ = unet_predict(p, ang, res, cfg["hybrid"].get("prior", "unet_mixed"))
        init = init.clamp(min=0).float()
    model, hist = fit_inr(p, ang, cfg, I0=I0, device=device, monitor=monitor,
                          writer=writer, verbose=verbose, init_image=init)
    fit_time = time.time() - t0
    mu = model.render(res, supersample=2).cpu().numpy()
    m, pred = evaluate(mu, sample, data_cfg["eval"], threshold=threshold)
    m["time_s"] = round(fit_time, 2)

    if out_dir is not None:
        out_dir = ensure_dir(out_dir)
        np.save(out_dir / "mu.npy", mu.astype(np.float32))
        save_json(m, out_dir / "metrics.json")
        save_json(hist, out_dir / "history.json")
        save_json({"cfg": cfg, "split": split, "seed": seed, "views": views, "I0": I0,
                   "git": git_hash()}, out_dir / "config.json")
    return m, mu, pred, hist, sample
