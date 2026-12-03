"""Run classical baselines (FBP, SART, SART+TV) over views x dose x phantoms.

Results are appended to results/baselines_<split>.csv, one row per run; runs
that already exist in the CSV are skipped, so the script can be resumed.

Usage:
    python scripts/run_baselines.py --split val
    python scripts/run_baselines.py --split test --views 8 16 32 64 --I0 1e4
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.baselines import fbp, sirt, sirt_tv  # noqa: E402
from physistruct.data import get_measurement, load_sample  # noqa: E402
from physistruct.metrics import evaluate  # noqa: E402
from physistruct.utils import (PROJECT_ROOT, ensure_dir, get_device, i0_tag,  # noqa: E402
                               load_config, split_seeds)
from physistruct.viz import crack_zoom_box, plot_comparison  # noqa: E402

METHODS = {
    "fbp": lambda p, a, res, kw: fbp(p, a, res, **kw),
    "sart": lambda p, a, res, kw: sirt(p, a, res, n_subsets=len(a), support_radius=0.9, **kw),
    "sart_tv": lambda p, a, res, kw: sirt_tv(p, a, res, n_subsets=len(a), support_radius=0.9, **kw),
}
DEFAULTS = {"fbp": {"window": "hann"}, "sart": {"n_iter": 3, "relax": 1.0},
            "sart_tv": {"n_iter": 3, "relax": 1.0, "tv_weight": 0.02}}


def load_tuned():
    path = PROJECT_ROOT / "configs" / "baselines_tuned.yaml"
    if not path.exists():
        print("warning: configs/baselines_tuned.yaml not found, using untuned defaults")
        return {}
    with open(path) as f:
        return yaml.safe_load(f)


def settings_for(tuned, method, V, default_thr):
    """Tuned (params, threshold) for this view count, or the nearest tuned one."""
    table = tuned.get(method)
    if not table:
        return DEFAULTS[method], default_thr
    key = min(table, key=lambda k: abs(int(k) - V))
    return table[key]["params"], table[key]["threshold"]


def parse_i0(vals):
    return [None if v.lower() in ("none", "inf", "null") else float(v) for v in vals]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default_2d.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--views", nargs="+", type=int, default=None)
    ap.add_argument("--I0", nargs="+", default=None)
    ap.add_argument("--figures", type=int, default=1, help="save figures for the first N phantoms")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    res = cfg["data"]["recon_res"]
    views = args.views or [v for v in cfg["ct"]["views"]]
    doses = parse_i0(args.I0) if args.I0 else [1e4]
    seeds = split_seeds(cfg, args.split)

    tuned = load_tuned()
    out_csv = ensure_dir("results") / f"baselines_{args.split}.csv"
    fig_dir = ensure_dir(f"results/figs/baselines_{args.split}")
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv, dtype={"I0": str})
        done = set(zip(prev.method, prev.views, prev.I0.astype(str), prev.seed))

    for si, seed in enumerate(seeds):
        sample = load_sample(cfg, args.split, seed)
        for V in views:
            for I0 in doses:
                p, ang = get_measurement(sample, V, I0, device)
                recons = []
                for name in args.methods:
                    key = (name, V, i0_tag(I0), seed)
                    if key in done and si >= args.figures:
                        continue
                    params, thr = settings_for(tuned, name, V, cfg["eval"]["crack_threshold"])
                    t0 = time.time()
                    with torch.enable_grad():
                        rec = METHODS[name](p, ang, res, params).detach().cpu().numpy()
                    dt = time.time() - t0
                    m, pred = evaluate(rec, sample, cfg["eval"], threshold=thr)
                    recons.append((name.upper().replace("_", "+"), rec, pred, m))
                    if key not in done:
                        row = {"method": name, "views": V, "I0": i0_tag(I0), "seed": seed,
                               "time_s": round(dt, 3), **m}
                        pd.DataFrame([row]).to_csv(out_csv, mode="a", index=False,
                                                   header=not out_csv.exists())
                        done.add(key)
                    print(f"seed {seed} V={V:3d} I0={i0_tag(I0):>4} {name:8s} "
                          f"PSNR {m['psnr']:5.2f}  SSIM {m['ssim']:.3f}  "
                          f"Dice {m['dice']:.3f}  Dice_tol {m['dice_tol']:.3f}  ({dt:.1f}s)")
                if si < args.figures and recons:
                    plot_comparison(sample, recons,
                                    fig_dir / f"phantom{seed}_v{V}_I{i0_tag(I0)}.png",
                                    zoom=crack_zoom_box(sample["crack"]),
                                    suptitle=f"phantom {seed}, {V} views, I0={i0_tag(I0)}")

    df = pd.read_csv(out_csv, dtype={"I0": str})
    summary = (df.groupby(["method", "views", "I0"])[["psnr", "ssim", "dice", "dice_tol", "chamfer_px"]]
               .agg(["mean", "std"]).round(3))
    print("\n", summary.to_string())
    print(f"\nresults: {out_csv.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
