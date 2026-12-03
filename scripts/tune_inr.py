"""Grid-search INR hyperparameters (and the crack threshold) on the validation split.

Every combination of the --grid values is fitted on all validation phantoms at
one tuning setting (default 16 views, I0 = 1e4). Reconstructions are cached,
so the search can be interrupted and resumed, and the crack threshold is
chosen jointly by re-segmenting the cached reconstructions.

Usage:
    python scripts/tune_inr.py --config configs/physistruct_2d.yaml --tag phys16 \
        --grid loss.w_tv=0,3e-6,1e-5,3e-5 loss.w_mat=0,3e-3,1e-2,3e-2
    python scripts/tune_inr.py --config configs/inr_grid_2d.yaml --tag plain16    # threshold only
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
from physistruct.data import load_sample  # noqa: E402
from physistruct.metrics import evaluate  # noqa: E402
from physistruct.runner import apply_overrides, parse_i0, run_one  # noqa: E402
from physistruct.utils import ensure_dir, get_device, load_config, split_seeds  # noqa: E402

THRESHOLDS = [round(float(t), 2) for t in np.arange(0.30, 0.96, 0.05)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-config", default="configs/default_2d.yaml")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--grid", nargs="*", default=[], help="key=v1,v2,... (cartesian product)")
    ap.add_argument("--set", nargs="*", default=[], help="fixed overrides for all runs")
    ap.add_argument("--views", type=int, default=16)
    ap.add_argument("--I0", default="1e4")
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    base = apply_overrides(load_config(args.config), args.set)
    data_cfg = load_config(args.data_config)
    device = get_device()
    I0 = parse_i0(args.I0)
    seeds = split_seeds(data_cfg, args.split)
    samples = {s: load_sample(data_cfg, args.split, s) for s in seeds}

    keys = [g.split("=", 1)[0] for g in args.grid]
    values = [g.split("=", 1)[1].split(",") for g in args.grid]
    combos = list(itertools.product(*values)) or [()]
    root = ensure_dir(f"results/tune/{args.tag}")
    print(f"{len(combos)} configs x {len(seeds)} phantoms at {args.views} views, I0={args.I0}")

    rows = []
    for ci, combo in enumerate(combos):
        overrides = [f"{k}={v}" for k, v in zip(keys, combo)]
        name = "_".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, combo)) or "base"
        cfg = apply_overrides(base, overrides)
        mus, times = {}, []
        for s in seeds:
            out = root / name / str(s)
            if (out / "mu.npy").exists():
                mus[s] = np.load(out / "mu.npy")
                continue
            m, mu, *_ = run_one(cfg, data_cfg, args.split, s, args.views, I0, device,
                                out_dir=out, sample=samples[s])
            mus[s] = mu
            times.append(m["time_s"])

        best = None
        for thr in THRESHOLDS:
            ms = [evaluate(mus[s], samples[s], data_cfg["eval"], threshold=thr, fast=True)[0]
                  for s in seeds]
            score = np.mean([m["dice_tol"] for m in ms])
            if best is None or score > best[0]:
                best = (score, thr, ms)
        score, thr, ms = best
        row = {"config": name, **dict(zip(keys, combo)), "threshold": thr,
               "dice_tol": round(score, 4),
               "dice_tol_std": round(float(np.std([m["dice_tol"] for m in ms])), 4),
               "dice": round(float(np.mean([m["dice"] for m in ms])), 4),
               "psnr": round(float(np.mean([m["psnr"] for m in ms])), 2),
               "time_s": round(float(np.mean(times)), 1) if times else None}
        rows.append(row)
        print(f"[{ci + 1}/{len(combos)}] {name:40s} thr {thr:.2f}  Dice_tol {score:.3f}"
              f" (+-{row['dice_tol_std']:.3f})  Dice {row['dice']:.3f}  PSNR {row['psnr']:.2f}",
              flush=True)

    df = pd.DataFrame(rows).sort_values("dice_tol", ascending=False)
    df.to_csv(root.parent / f"{args.tag}.csv", index=False)
    print("\n" + df.head(10).to_string(index=False))
    top = df.iloc[0]
    best_cfg = {"overrides": {k: yaml.safe_load(str(top[k])) for k in keys},
                "threshold": float(top["threshold"]), "val_dice_tol": float(top["dice_tol"])}
    with open(root.parent / f"{args.tag}_best.yaml", "w") as f:
        yaml.safe_dump(best_cfg, f, sort_keys=False)
    print(f"\nbest: {best_cfg}")


if __name__ == "__main__":
    main()
