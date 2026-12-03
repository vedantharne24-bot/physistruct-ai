"""Phase 7: 3D reconstruction experiments (resumable).

Methods: slice-wise FBP / SART / SART+TV (exact for parallel beams) and the 3D
plain INR and PhysiStruct INR. Crack thresholds are tuned per method on the 3D
val split (--tune), then frozen for the test split.

Usage:
    python scripts/run_3d.py --tune                     # val: choose thresholds
    python scripts/run_3d.py --split test --views 16 32
Outputs: results/experiments3d_<split>.csv, results/recons3d/<split>/<method>/*.npy
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
from physistruct.baselines import fbp, sirt, slicewise, tv_denoise  # noqa: E402
from physistruct.data import get_measurement, load_sample  # noqa: E402
from physistruct.metrics import evaluate  # noqa: E402
from physistruct.runner import apply_overrides  # noqa: E402
from physistruct.train import fit_inr  # noqa: E402
from physistruct.utils import (PROJECT_ROOT, ensure_dir, get_device, i0_tag,  # noqa: E402
                               load_config, set_seed, split_seeds)

PLAIN = ["loss.data=mse", "loss.w_tv=0", "loss.w_mat=0", "loss.w_sup=0"]
METHODS = ["fbp", "sart", "sart_tv", "plain_inr", "physistruct"]
THRESHOLDS = [round(float(t), 2) for t in np.arange(0.30, 0.96, 0.05)]


def baseline_params(method, V):
    with open(PROJECT_ROOT / "configs/baselines_tuned.yaml") as f:
        table = yaml.safe_load(f)[method]
    return table[min(table, key=lambda k: abs(int(k) - V))]["params"]


def threshold_for(thresholds, method, V, default):
    """Thresholds are stored per method as a float or a {views: threshold} map."""
    t = thresholds.get(method, default)
    if isinstance(t, dict):
        return t.get(V, t[min(t, key=lambda k: abs(int(k) - V))])
    return t


def reconstruct(method, p, ang, res, device, inr_cfg):
    t0 = time.time()
    if method == "fbp":
        mu = slicewise(fbp, p, ang, res, **baseline_params("fbp", len(ang)))
    elif method in ("sart", "sart_tv"):
        kw = dict(baseline_params(method, len(ang)))
        tvw = kw.pop("tv_weight", None)
        with torch.enable_grad():
            mu = slicewise(sirt, p, ang, res, n_subsets=len(ang), support_radius=0.9, **kw)
        if tvw is not None:
            mu = tv_denoise(mu, tvw)                    # 3D TV denoising of the volume
    else:
        cfg = inr_cfg if method == "physistruct" else apply_overrides(inr_cfg, PLAIN)
        set_seed(cfg["train"]["seed"])
        model, _ = fit_inr(p, ang, cfg, I0=inr_cfg["_I0"], device=device)
        mu = model.render3d(res)
    return mu.detach().cpu().numpy().astype(np.float32), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-config", default="configs/default_3d.yaml")
    ap.add_argument("--inr-config", default="configs/physistruct_3d.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--views", nargs="+", type=int, default=[16])
    ap.add_argument("--I0", type=float, default=1e4)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--tune", action="store_true", help="choose thresholds on val")
    args = ap.parse_args()

    data_cfg = load_config(args.data_config)
    inr_cfg = load_config(args.inr_config)
    inr_cfg["_I0"] = args.I0
    device = get_device()
    res = data_cfg["data"]["recon_res"]
    split = "val" if args.tune else args.split
    thr_path = PROJECT_ROOT / "configs/thresholds_3d.yaml"
    thresholds = {}
    if thr_path.exists():
        with open(thr_path) as f:
            thresholds = yaml.safe_load(f) or {}

    out_csv = ensure_dir("results") / f"experiments3d_{split}.csv"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv, dtype={"I0": str})
        done = set(zip(prev.method, prev.views, prev.seed))

    tune_store = {}
    for seed in split_seeds(data_cfg, split):
        sample = load_sample(data_cfg, split, seed)
        for V in args.views:
            p, ang = get_measurement(sample, V, args.I0, device)
            for m in args.methods:
                rec_path = ensure_dir(f"results/recons3d/{split}/{m}") / f"{seed}_v{V}_I{i0_tag(args.I0)}.npy"
                if rec_path.exists():
                    mu = np.load(rec_path).astype(np.float32)
                    dt = None
                else:
                    mu, dt = reconstruct(m, p, ang, res, device, inr_cfg)
                    np.save(rec_path, mu.astype(np.float16))
                if args.tune:
                    tune_store.setdefault((m, V), []).append((mu, sample))
                    print(f"val seed {seed} V={V} {m}: reconstructed"
                          + (f" in {dt:.0f}s" if dt else " (cached)"), flush=True)
                    continue
                if (m, V, seed) in done:
                    continue
                thr = threshold_for(thresholds, m, V, data_cfg["eval"]["crack_threshold"])
                metrics, _ = evaluate(mu, sample, data_cfg["eval"], threshold=thr)
                metrics["time_s"] = round(dt, 1) if dt else None
                row = {"method": m, "views": V, "I0": i0_tag(args.I0), "seed": seed, **metrics}
                pd.DataFrame([row]).to_csv(out_csv, mode="a", index=False, header=not out_csv.exists())
                print(f"seed {seed} V={V} {m:12s} PSNR {metrics['psnr']:5.2f}  "
                      f"Dice_tol {metrics['dice_tol']:.3f}  Dice {metrics['dice']:.3f}"
                      + (f"  ({dt:.0f}s)" if dt else ""), flush=True)

    if args.tune:
        for (m, V), items in tune_store.items():
            scores = {t: np.mean([evaluate(mu, s, data_cfg["eval"], threshold=t, fast=True)[0]["dice_tol"]
                                  for mu, s in items]) for t in THRESHOLDS}
            best = float(max(scores, key=scores.get))
            if not isinstance(thresholds.get(m), dict):
                thresholds[m] = {}
            thresholds[m][int(V)] = best
            print(f"{m:12s} V={V:3d} threshold {best:.2f}  val Dice_tol {scores[best]:.3f}")
        with open(thr_path, "w") as f:
            f.write("# Crack thresholds for 3D methods, tuned on the 3D val split by run_3d.py --tune\n")
            yaml.safe_dump(thresholds, f)


if __name__ == "__main__":
    main()
