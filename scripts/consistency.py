"""Measurement consistency: does each reconstruction explain the scan it came from?

Every saved reconstruction is masked to the specimen support (known, as for the
support prior; this ignores leftover streaks outside the object, which the
U-Nets never learn to remove), re-projected, and compared with the noisy
measurement it was reconstructed from:

  chi2 = mean over rays of (A mu - p_meas)^2 * I0 * exp(-p_meas)

The Poisson variance of a log-measurement is ~ 1 / (I0 e^-p), so an image that
explains the data to the noise level gives chi2 ~ 1, chi2 < 1 means it also fits
the noise, and chi2 >> 1 means the image contradicts the measured projections.
chi2 needs no ground truth, so it can flag failures on real scans.
gt = the true phantom at reconstruction resolution (reference).

Usage:
    python scripts/consistency.py
Writes results/tables/consistency.md and results/consistency.csv (per specimen)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from physistruct.ct import forward_project  # noqa: E402
from physistruct.data import get_measurement, load_sample  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, load_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_ood import set_config  # noqa: E402

METHODS = ["gt", "fbp", "sart", "sart_tv", "plain_inr", "unet16", "unet_mixed", "physistruct", "hybrid"]
TEST = [(8, 1e4), (16, 1e4), (32, 1e4), (16, 1e3)]
OOD = {"networks": range(5000, 5010), "material": range(5100, 5110), "square": range(5200, 5210)}
ROWS = []


def chi2(mu, smp, V, I0, dev):
    p, ang = get_measurement(smp, V, I0, dev)
    mu = torch.from_numpy(np.asarray(mu, np.float32) * smp["object"]).to(dev)
    r = forward_project(mu, ang, p.shape[1], 2 * mu.shape[0]) - p
    return float((r ** 2 * I0 * torch.exp(-p)).mean())


def column(cfg, split, seeds, path, V, I0, dev):
    """chi2 per method for one setting; also records every specimen in ROWS."""
    out = {}
    for m in METHODS:
        vals = []
        for s in seeds:
            smp = load_sample(cfg, split, s)
            f = PROJECT_ROOT / path.format(m=m, s=s)
            if m == "gt":
                vals.append(chi2(smp["mu"], smp, V, I0, dev))
            elif f.exists():
                vals.append(chi2(np.load(f), smp, V, I0, dev))
            else:
                continue
            ROWS.append({"group": split, "views": V, "I0": I0, "method": m, "seed": s, "chi2": vals[-1]})
        out[m] = f"{np.mean(vals):.2f} [{np.min(vals):.2f}–{np.max(vals):.2f}]" if vals else "–"
    return out


def table(title, cols):
    lines = [f"\n#### {title}\n", "| Method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for m in METHODS:
        lines.append(f"| {m} | " + " | ".join(cols[c][m] for c in cols) + " |")
    return lines


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_config("configs/default_2d.yaml")
    lines = ["### Measurement consistency: chi2 per ray, mean [min–max] over specimens\n",
             "~1 = explains the scan to the noise level; < 1 = also fits the noise; >> 1 = contradicts the scan. "
             "Reconstructions masked to the specimen support. No ground truth is needed to compute it.\n"]
    cols = {}
    for V, I0 in TEST:
        tag = f"I1e{int(np.log10(I0))}"
        cols[f"{V} views, I₀ = {I0:.0e}"] = column(base, "test", range(2000, 2020),
                                                   f"results/recons/test/{{m}}/{{s}}_v{V}_{tag}.npy", V, I0, dev)
    lines += table("Test split (n = 20)", cols)
    ood = load_config("configs/ood_2d.yaml")
    cols = {name: column(set_config(base, ood, name), name, seeds,
                         f"results/recons/ood/{name}/{{m}}/{{s}}_v16.npy", 16, 1e4, dev)
            for name, seeds in OOD.items()}
    lines += table("E8 distribution shift, 16 views, I₀ = 10⁴ (n = 10 per set)", cols)
    text = "\n".join(lines) + "\n"
    (ensure_dir("results/tables") / "consistency.md").write_text(text, encoding="utf-8")
    pd.DataFrame(ROWS).to_csv(PROJECT_ROOT / "results/consistency.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
