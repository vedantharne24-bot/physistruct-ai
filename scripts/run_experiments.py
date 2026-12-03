"""Run the Phase 6 experiment matrix (resumable).

Every (method, views, I0, phantom) combination is run once; results are
appended to results/experiments_<split>.csv and reconstructions are saved to
results/recons/<split>/<method>/ for the figures. Rows that already exist are
skipped, so the script can be interrupted and restarted at any time.

Usage:
    python scripts/run_experiments.py --tune-thresholds          # on val, once
    python scripts/run_experiments.py --exp E1_views             # on test
    python scripts/run_experiments.py --exp E1_views E2_noise E3_ablation
    python scripts/run_experiments.py --exp E1_views --seeds 2000 2001   # quick subset
"""

import argparse
import subprocess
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
from physistruct.baselines import fbp, sirt, sirt_tv  # noqa: E402
from physistruct.data import get_measurement, load_sample  # noqa: E402
from physistruct.metrics import evaluate  # noqa: E402
from physistruct.runner import apply_overrides, parse_i0, run_one  # noqa: E402
from physistruct.utils import (PROJECT_ROOT, ensure_dir, get_device, i0_tag,  # noqa: E402
                               load_config, split_seeds)

BASELINES = {
    "fbp": lambda p, a, res, kw: fbp(p, a, res, **kw),
    "sart": lambda p, a, res, kw: sirt(p, a, res, n_subsets=len(a), support_radius=0.9, **kw),
    "sart_tv": lambda p, a, res, kw: sirt_tv(p, a, res, n_subsets=len(a), support_radius=0.9, **kw),
}


def load_yaml(path):
    path = PROJECT_ROOT / path
    if not path.exists():
        return None
    with open(path) as f:
        return yaml.safe_load(f)


def baseline_settings(tuned, method, V):
    table = tuned[method]
    key = min(table, key=lambda k: abs(int(k) - V))
    return table[key]["params"], table[key]["threshold"]


def inr_threshold(spec, name, V=None):
    """Crack threshold for an INR method, tuned on val: per view count if
    results/tune/<name>_v<V>_best.yaml exists (same protocol as the baselines),
    else the threshold tuned at the tuning setting. Returns (thr, tuned?)."""
    base = spec.get("threshold_from", name)
    for tag in ([f"{base}_v{V}"] if V is not None else []) + [base]:
        best = load_yaml(f"results/tune/{tag}_best.yaml")
        if best:
            return best["threshold"], True
    return None, False


def inr_settings(spec, name, V=None):
    """(cfg, threshold, tuned?) for an INR method."""
    cfg = apply_overrides(load_config(spec["config"]), spec.get("set", []))
    thr, tuned = inr_threshold(spec, name, V)
    if thr is None:
        thr = cfg.get("eval", {}).get("threshold", 0.5)
    return cfg, thr, tuned


def tune_thresholds(exp_cfg, args):
    """Tune the crack threshold of every INR method on val (no other hyperparameters)."""
    tv, ti = exp_cfg["tune"]["views"], exp_cfg["tune"]["I0"]
    for name, spec in exp_cfg["methods"].items():
        if args.methods and name not in args.methods:
            continue
        if ("baseline" in spec or "threshold_from" in spec or "unet" in spec
                or (PROJECT_ROOT / f"results/tune/{name}_best.yaml").exists()):
            continue
        cmd = [sys.executable, "scripts/tune_inr.py", "--config", spec["config"], "--tag", name,
               "--views", str(tv), "--I0", str(ti)]
        if spec.get("set"):
            cmd += ["--set", *spec["set"]]
        print("tuning threshold:", name, flush=True)
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-config", default="configs/experiments_2d.yaml")
    ap.add_argument("--data-config", default="configs/default_2d.yaml")
    ap.add_argument("--exp", nargs="*", default=[])
    ap.add_argument("--split", default="test")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--methods", nargs="*", default=None, help="restrict to these methods")
    ap.add_argument("--views", nargs="*", type=int, default=None, help="restrict to these view counts")
    ap.add_argument("--tune-thresholds", action="store_true")
    args = ap.parse_args()

    exp_cfg = load_yaml(args.exp_config)
    if args.tune_thresholds:
        tune_thresholds(exp_cfg, args)
        if not args.exp:
            return

    data_cfg = load_config(args.data_config)
    tuned_baselines = load_yaml("configs/baselines_tuned.yaml")
    device = get_device()
    res = data_cfg["data"]["recon_res"]
    seeds = args.seeds or split_seeds(data_cfg, args.split)

    jobs = []
    for e in args.exp:
        spec = exp_cfg["experiments"][e]
        for m in spec["methods"]:
            if args.methods and m not in args.methods:
                continue
            if "unet" in exp_cfg["methods"][m]:          # evaluated by scripts/unet_eval.py
                continue
            for V in spec["views"]:
                if args.views and V not in args.views:
                    continue
                for I0 in spec["I0"]:
                    for s in seeds:
                        jobs.append((m, V, parse_i0(I0), s))
    jobs = list(dict.fromkeys(jobs))                    # experiments overlap; run once

    out_csv = ensure_dir("results") / f"experiments_{args.split}.csv"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv, dtype={"I0": str})
        done = set(zip(prev.method, prev.views, prev.I0.astype(str), prev.seed))
    todo = [j for j in jobs if (j[0], j[1], i0_tag(j[2]), j[3]) not in done]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)

    for m in {j[0] for j in todo}:
        spec = exp_cfg["methods"][m]
        if "baseline" not in spec and not inr_settings(spec, m)[2]:
            print(f"warning: no tuned threshold for {m}; run --tune-thresholds first", flush=True)

    samples = {}
    t_start = time.time()
    for k, (m, V, I0, s) in enumerate(todo):
        if s not in samples:
            samples[s] = load_sample(data_cfg, args.split, s)
        sample = samples[s]
        spec = exp_cfg["methods"][m]
        t0 = time.time()
        if "baseline" in spec:
            params, thr = baseline_settings(tuned_baselines, spec["baseline"], V)
            p, ang = get_measurement(sample, V, I0, device)
            with torch.enable_grad():
                mu = BASELINES[spec["baseline"]](p, ang, res, params).detach().cpu().numpy()
            metrics, _ = evaluate(mu, sample, data_cfg["eval"], threshold=thr)
            metrics["time_s"] = round(time.time() - t0, 2)
        else:
            cfg, thr, _ = inr_settings(spec, m, V)
            metrics, mu, *_ = run_one(cfg, data_cfg, args.split, s, V, I0, device,
                                      threshold=thr, sample=sample)

        rec_dir = ensure_dir(f"results/recons/{args.split}/{m}")
        np.save(rec_dir / f"{s}_v{V}_I{i0_tag(I0)}.npy", mu.astype(np.float16))
        row = {"method": m, "views": V, "I0": i0_tag(I0), "seed": s, **metrics}
        pd.DataFrame([row]).to_csv(out_csv, mode="a", index=False, header=not out_csv.exists())

        eta = (time.time() - t_start) / (k + 1) * (len(todo) - k - 1)
        print(f"[{k + 1}/{len(todo)}] {m:12s} V={V:3d} I0={i0_tag(I0):>4} seed {s}  "
              f"PSNR {metrics['psnr']:5.2f}  Dice_tol {metrics['dice_tol']:.3f}  "
              f"({metrics['time_s']:.0f}s, ETA {eta / 60:.0f} min)", flush=True)

    print(f"\ndone. results: {out_csv.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
