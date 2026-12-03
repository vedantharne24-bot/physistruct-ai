"""E8: evaluate every method on the distribution-shift sets (configs/ood_2d.yaml).

Nothing is re-tuned: all hyperparameters and crack thresholds are the ones
tuned on the standard val split (per view count). For the "material" set, the
known material phases are given to the physics prior (the material of an
inspected part is known); `physistruct_blind` keeps the default phases.
The crack threshold of attenuation-based methods is relative to the matrix
attenuation, so it adapts to the material for every method except the U-Nets.

Usage:
    python scripts/run_ood.py [--sets networks material square] [--views 16 8]
Outputs: results/experiments_ood.csv, results/tables/E8_ood.md, results/recons/ood/...
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from physistruct.baselines import fbp, sirt, sirt_tv  # noqa: E402
from physistruct.data import get_measurement, load_sample  # noqa: E402
from physistruct.metrics import evaluate, evaluate_mask  # noqa: E402
from physistruct.runner import apply_overrides  # noqa: E402
from physistruct.train import fit_inr  # noqa: E402
from physistruct.unet import unet_predict  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, get_device, load_config, set_seed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_ood import set_config  # noqa: E402
from run_experiments import baseline_settings, inr_threshold, load_yaml  # noqa: E402

METHODS = ["fbp", "sart", "sart_tv", "plain_inr", "unet16", "unet_mixed", "physistruct", "hybrid",
           "physistruct_blind"]
BASE = {"fbp": lambda p, a, r, kw: fbp(p, a, r, **kw),
        "sart": lambda p, a, r, kw: sirt(p, a, r, n_subsets=len(a), support_radius=0.9, **kw),
        "sart_tv": lambda p, a, r, kw: sirt_tv(p, a, r, n_subsets=len(a), support_radius=0.9, **kw)}
INR_CFG = {"plain_inr": "configs/inr_grid_2d.yaml", "physistruct": "configs/physistruct_2d.yaml",
           "hybrid": "configs/hybrid_2d.yaml", "physistruct_blind": "configs/physistruct_2d.yaml"}


def fit_inr_mu(cfg, p, ang, I0, device, res):
    set_seed(cfg["train"]["seed"])
    init = None
    if cfg.get("hybrid"):
        init, _ = unet_predict(p, ang, res, cfg["hybrid"].get("prior", "unet_mixed"))
        init = init.clamp(min=0).float()
    model, _ = fit_inr(p, ang, cfg, I0=I0, device=device, init_image=init)
    return model.render(res, supersample=2).cpu().numpy()


def summarize(df):
    lines = ["### E8: distribution shift (no re-tuning; thresholds from the standard val split)\n",
             "Crack Dice (1px tolerance), mean ± std over specimens; p: paired Wilcoxon vs PhysiStruct.\n"]
    ood = load_config("configs/ood_2d.yaml")
    for name in df.set.unique():
        for V in sorted(df.views.unique(), reverse=True):
            d = df[(df.set == name) & (df.views == V)]
            if d.empty:
                continue
            lines += [f"\n#### {name}: {ood['sets'][name]['description']} · {V} views (n = {d.seed.nunique()})\n",
                      "| Method | Dice (tol.) | Dice (strict) | PSNR | p vs PhysiStruct |", "|---|---|---|---|---|"]
            ref = d[d.method == "physistruct"].set_index("seed").dice_tol
            for m in METHODS:
                g = d[d.method == m]
                if g.empty:
                    continue
                pv = "–"
                if m != "physistruct" and len(ref) >= 5:
                    q = g.set_index("seed").dice_tol.reindex(ref.index)
                    if q.notna().all() and not np.allclose(q.values, ref.values):
                        pv = f"{wilcoxon(ref.values, q.values).pvalue:.3g}"
                lines.append(f"| {m} | {g.dice_tol.mean():.3f} ± {g.dice_tol.std():.3f} | {g.dice.mean():.3f} | "
                             f"{g.psnr.mean():.2f} | {pv} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--views", nargs="*", type=int, default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    args = ap.parse_args()

    base_cfg = load_config("configs/default_2d.yaml")
    ood = load_config("configs/ood_2d.yaml")
    exp_cfg = load_yaml("configs/experiments_2d.yaml")
    tuned_b = load_yaml("configs/baselines_tuned.yaml")
    unet_thr = load_yaml("results/tune/unet_thresholds.yaml") or {}
    device = get_device()
    res = base_cfg["data"]["recon_res"]
    I0 = float(ood["I0"])
    views = args.views or ood["views"]
    sets = args.sets or list(ood["sets"])
    methods = args.methods or METHODS

    out_csv = ensure_dir("results") / "experiments_ood.csv"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(zip(prev.set, prev.method, prev.views, prev.seed))

    t_start, n = time.time(), 0
    for name in sets:
        spec = ood["sets"][name]
        cfg_set = set_config(base_cfg, ood, name)
        seeds = range(spec["seeds"]["start"], spec["seeds"]["start"] + spec["seeds"]["count"])
        for seed in seeds:
            sample = load_sample(cfg_set, name, seed)
            mu_m = float(sample["meta"].get("mu_matrix", 1.0))
            for V in views:
                p, ang = get_measurement(sample, V, I0, device)
                for m in methods:
                    if m == "physistruct_blind" and name != "material":
                        continue
                    if (name, m, V, seed) in done:
                        continue
                    t0 = time.time()
                    rec_dir = ensure_dir(f"results/recons/ood/{name}/{m}")
                    if m in BASE:
                        params, thr = baseline_settings(tuned_b, m, V)
                        with torch.enable_grad():
                            mu = BASE[m](p, ang, res, params).detach().cpu().numpy()
                        met, _ = evaluate(mu, sample, cfg_set["eval"], mu_matrix=mu_m, threshold=thr)
                    elif m.startswith("unet"):
                        mu_t, prob_t = unet_predict(p, ang, res, m)
                        mu, prob = mu_t.cpu().numpy(), prob_t.cpu().numpy()
                        thr = unet_thr[m][min(unet_thr[m], key=lambda k: abs(int(k) - V))]
                        met, _ = evaluate_mask(mu, prob, sample, cfg_set["eval"], thr)
                        np.save(ensure_dir(f"results/recons/ood/{name}/{m}_prob") / f"{seed}_v{V}.npy",
                                prob.astype(np.float16))
                    else:
                        cfg = copy.deepcopy(load_config(INR_CFG[m]))
                        if name == "material" and m in ("physistruct", "hybrid"):
                            cfg["loss"]["phases"] = spec["phases"]
                        mspec = exp_cfg["methods"].get("physistruct" if m == "physistruct_blind" else m, {})
                        thr, _ = inr_threshold(mspec, "physistruct" if m == "physistruct_blind" else m, V)
                        thr = thr if thr is not None else cfg.get("eval", {}).get("threshold", 0.9)
                        mu = fit_inr_mu(cfg, p, ang, I0, device, res)
                        met, _ = evaluate(mu, sample, cfg_set["eval"], mu_matrix=mu_m, threshold=thr)
                    np.save(rec_dir / f"{seed}_v{V}.npy", mu.astype(np.float16))
                    row = {"set": name, "method": m, "views": V, "seed": seed, **met,
                           "time_s": round(time.time() - t0, 2)}
                    pd.DataFrame([row]).to_csv(out_csv, mode="a", index=False, header=not out_csv.exists())
                    n += 1
                    print(f"[{name}] seed {seed} V={V:2d} {m:18s} Dice_tol {met['dice_tol']:.3f}  "
                          f"PSNR {met['psnr']:5.2f}  ({time.time() - t0:.0f}s, {n} runs, "
                          f"{(time.time() - t_start) / 60:.0f} min)", flush=True)

    df = pd.read_csv(out_csv)
    text = summarize(df)
    (ensure_dir("results/tables") / "E8_ood.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
