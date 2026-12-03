"""Tune 3D PhysiStruct loss weights (and crack threshold) on the 3D val split.

Same protocol as the 2D tuning: every combination of --grid values is fitted on
the val specimens at one setting, reconstructions are cached (resumable), and
the threshold is chosen jointly.

Usage:
    python scripts/tune_3d.py --views 8 --grid loss.w_tv=3e-6,1e-5,3e-5 loss.w_mat=3e-3,1e-2
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
from physistruct.data import get_measurement, load_sample  # noqa: E402
from physistruct.metrics import evaluate  # noqa: E402
from physistruct.runner import apply_overrides  # noqa: E402
from physistruct.train import fit_inr  # noqa: E402
from physistruct.utils import ensure_dir, get_device, load_config, set_seed, split_seeds  # noqa: E402

THRESHOLDS = [round(float(t), 2) for t in np.arange(0.30, 0.96, 0.05)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-config", default="configs/default_3d.yaml")
    ap.add_argument("--inr-config", default="configs/physistruct_3d.yaml")
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--I0", type=float, default=1e4)
    ap.add_argument("--grid", nargs="*", default=[])
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="phys3d")
    args = ap.parse_args()

    data_cfg = load_config(args.data_config)
    base = apply_overrides(load_config(args.inr_config), args.set)
    device = get_device()
    res = data_cfg["data"]["recon_res"]
    seeds = split_seeds(data_cfg, "val")
    samples = {s: load_sample(data_cfg, "val", s) for s in seeds}
    keys = [g.split("=", 1)[0] for g in args.grid]
    values = [g.split("=", 1)[1].split(",") for g in args.grid]
    root = ensure_dir(f"results/tune3d/{args.tag}_v{args.views}")

    rows = []
    for combo in itertools.product(*values):
        name = "_".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, combo)) or "base"
        cfg = apply_overrides(base, [f"{k}={v}" for k, v in zip(keys, combo)])
        mus = {}
        for s in seeds:
            path = root / name / f"{s}.npy"
            if path.exists():
                mus[s] = np.load(path).astype(np.float32)
                continue
            p, ang = get_measurement(samples[s], args.views, args.I0, device)
            set_seed(cfg["train"]["seed"])
            model, _ = fit_inr(p, ang, cfg, I0=args.I0, device=device)
            mus[s] = model.render3d(res).cpu().numpy()
            ensure_dir(path.parent)
            np.save(path, mus[s].astype(np.float16))
        scores = {t: [evaluate(mus[s], samples[s], data_cfg["eval"], threshold=t, fast=True)[0]
                      for s in seeds] for t in THRESHOLDS}
        thr = max(scores, key=lambda t: np.mean([m["dice_tol"] for m in scores[t]]))
        ms = scores[thr]
        row = {"config": name, "threshold": thr,
               "dice_tol": round(float(np.mean([m["dice_tol"] for m in ms])), 4),
               "dice": round(float(np.mean([m["dice"] for m in ms])), 4),
               "psnr": round(float(np.mean([m["psnr"] for m in ms])), 2),
               "per_specimen": " ".join(f"{m['dice_tol']:.2f}" for m in ms)}
        rows.append(row)
        print(f"{name:32s} thr {thr:.2f}  Dice_tol {row['dice_tol']:.3f}  Dice {row['dice']:.3f}"
              f"  PSNR {row['psnr']:.2f}  [{row['per_specimen']}]", flush=True)
    df = pd.DataFrame(rows).sort_values("dice_tol", ascending=False)
    df.to_csv(root.parent / f"{args.tag}_v{args.views}.csv", index=False)
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
