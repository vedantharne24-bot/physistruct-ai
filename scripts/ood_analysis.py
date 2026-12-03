"""E8 follow-up: separate reconstruction quality from threshold calibration.

For every method, set and view count this reports
  fixed    crack Dice with the threshold tuned on the standard val split (the protocol)
  oracle   crack Dice with the single best threshold for that set (an UPPER BOUND, chosen
           on the test set itself; it only shows how much a better-calibrated
           threshold could recover, and is never used for claims)
  psnr     threshold-free image quality

Usage:
    python scripts/ood_analysis.py
Writes results/tables/E8_ood_oracle.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from physistruct.data import load_sample  # noqa: E402
from physistruct.metrics import evaluate, evaluate_mask  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, load_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_ood import set_config  # noqa: E402

MU_THR = [round(float(t), 2) for t in np.arange(0.30, 0.96, 0.05)]
PROB_THR = [round(float(t), 2) for t in np.arange(0.10, 0.91, 0.05)]
ORDER = ["fbp", "sart", "sart_tv", "plain_inr", "unet16", "unet_mixed", "physistruct", "hybrid", "physistruct_blind"]


def main():
    base = load_config("configs/default_2d.yaml")
    ood = load_config("configs/ood_2d.yaml")
    df = pd.read_csv(PROJECT_ROOT / "results/experiments_ood.csv")
    lines = ["### E8 follow-up: fixed vs oracle crack threshold\n",
             "fixed = threshold tuned on the standard val split (the protocol). oracle = best single threshold "
             "for that set, chosen on the test set itself: an upper bound, not a claim. PSNR is threshold-free.\n"]
    for name in df.set.unique():
        cfg = set_config(base, ood, name)
        for V in sorted(df.views.unique(), reverse=True):
            d = df[(df.set == name) & (df.views == V)]
            if d.empty:
                continue
            lines += [f"\n#### {name} · {V} views (n = {d.seed.nunique()})\n",
                      "| Method | Dice fixed | Dice oracle (thr) | PSNR |", "|---|---|---|---|"]
            for m in ORDER:
                g = d[d.method == m]
                if g.empty:
                    continue
                samples = [load_sample(cfg, name, int(s)) for s in g.seed]
                prob = m.startswith("unet")
                mus = [np.load(PROJECT_ROOT / f"results/recons/ood/{name}/{m}/{s}_v{V}.npy").astype(np.float32) for s in g.seed]
                probs = [np.load(PROJECT_ROOT / f"results/recons/ood/{name}/{m}_prob/{s}_v{V}.npy").astype(np.float32)
                         for s in g.seed] if prob else None
                best = (-1, None)
                for t in (PROB_THR if prob else MU_THR):
                    sc = []
                    for i, smp in enumerate(samples):
                        mu_m = float(smp["meta"].get("mu_matrix", 1.0))
                        met = (evaluate_mask(mus[i], probs[i], smp, cfg["eval"], t, fast=True)[0] if prob
                               else evaluate(mus[i], smp, cfg["eval"], mu_matrix=mu_m, threshold=t, fast=True)[0])
                        sc.append(met["dice_tol"])
                    if np.mean(sc) > best[0]:
                        best = (float(np.mean(sc)), t)
                lines.append(f"| {m} | {g.dice_tol.mean():.3f} | {best[0]:.3f} ({best[1]}) | {g.psnr.mean():.2f} |")
    text = "\n".join(lines) + "\n"
    (ensure_dir("results/tables") / "E8_ood_oracle.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
