"""E9: texture-aware crack detection.

The original crack detector calls a pixel "crack" when mu < t * mu_matrix (one global value).
On a textured material the matrix itself varies, so texture lows look like cracks. The
texture-aware detector compares each pixel with its *local* matrix level instead
(physistruct.metrics.local_background, smoothing scale LOCAL_SIGMA = 6 px, fixed in advance).

Protocol, as for every other method:
  1. its threshold t is tuned per method and view count on the 5 *validation* specimens only
  2. it is then applied once to the 20 test specimens and to the three unseen-specimen sets (E8)
  3. paired Wilcoxon tests against the global detector, same reconstructions

Only the crack *detection* changes: the reconstructions are the saved ones, nothing is refitted.
U-Nets have their own crack-probability head and are not affected.

Usage:
    python scripts/texture_detector.py
Writes results/tune/texture_thresholds.yaml, results/experiments_texture.csv,
results/tables/E9_texture.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from physistruct.data import load_sample  # noqa: E402
from physistruct.metrics import LOCAL_SIGMA, evaluate  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, load_config, split_seeds  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_ood import set_config  # noqa: E402

METHODS = ["fbp", "sart", "sart_tv", "plain_inr", "physistruct", "hybrid"]
LABEL = {"fbp": "FBP", "sart": "SART", "sart_tv": "SART+TV", "plain_inr": "Plain INR",
         "physistruct": "PhysiStruct", "hybrid": "PhysiStruct-Hybrid"}
VIEWS = [16, 8]
GRID = [round(float(t), 2) for t in np.arange(0.30, 0.96, 0.05)]
OOD_SETS = {"networks": "Crack networks", "material": "New, textured material", "square": "Square specimen"}


def score(mu, smp, ecfg, thr, mm=1.0):
    return evaluate(mu, smp, ecfg, mu_matrix=mm, threshold=thr, fast=True, local_sigma=LOCAL_SIGMA)[0]


def tune(base):
    """Best threshold of the texture-aware detector per method and view count, on val."""
    seeds = split_seeds(base, "val")
    samples = {s: load_sample(base, "val", s) for s in seeds}
    out = {}
    for m in METHODS:
        out[m] = {}
        for V in VIEWS:
            files = [PROJECT_ROOT / f"results/recons/val/{m}/{s}_v{V}_I1e4.npy" for s in seeds]
            if not all(f.exists() for f in files):
                print(f"  no val reconstructions for {m} at {V} views, skipped")
                continue
            mus = [np.load(f).astype(np.float32) for f in files]
            best = max(GRID, key=lambda t: np.mean([score(mu, samples[s], base["eval"], t)["dice_tol"]
                                                    for mu, s in zip(mus, seeds)]))
            out[m][V] = best
            print(f"  {m:12s} {V:2d} views -> threshold {best}")
    return out


def main():
    base = load_config("configs/default_2d.yaml")
    ood = load_config("configs/ood_2d.yaml")
    print("1. tuning on the validation specimens")
    thr = tune(base)
    ensure_dir("results/tune")
    (PROJECT_ROOT / "results/tune/texture_thresholds.yaml").write_text(
        "# texture-aware crack detector: thresholds tuned on val (scripts/texture_detector.py)\n"
        f"# local smoothing scale: {LOCAL_SIGMA} px\n" + yaml.safe_dump(thr, sort_keys=False), encoding="utf-8")

    print("2. scoring test and unseen-specimen sets")
    test = pd.read_csv(PROJECT_ROOT / "results/experiments_test.csv", dtype={"I0": str})
    oodr = pd.read_csv(PROJECT_ROOT / "results/experiments_ood.csv")
    rows = []
    for m in METHODS:
        for V in VIEWS:
            if V not in thr.get(m, {}):
                continue
            g = test[(test.method == m) & (test.views == V) & (test.I0 == "1e4")].set_index("seed")
            for s in split_seeds(base, "test"):
                f = PROJECT_ROOT / f"results/recons/test/{m}/{s}_v{V}_I1e4.npy"
                if not f.exists() or s not in g.index:
                    continue
                r = score(np.load(f).astype(np.float32), load_sample(base, "test", s), base["eval"], thr[m][V])
                rows.append({"set": "test", "method": m, "views": V, "seed": s, "dice_global": g.loc[s, "dice_tol"],
                             "dice_texture": r["dice_tol"], "threshold": thr[m][V]})
            for name in OOD_SETS:
                cfg = set_config(base, ood, name)
                g = oodr[(oodr.set == name) & (oodr.method == m) & (oodr.views == V)].set_index("seed")
                for s in g.index:
                    smp = load_sample(cfg, name, int(s))
                    mm = float(smp["meta"].get("mu_matrix", 1.0))
                    mu = np.load(PROJECT_ROOT / f"results/recons/ood/{name}/{m}/{s}_v{V}.npy").astype(np.float32)
                    r = score(mu, smp, cfg["eval"], thr[m][V], mm)
                    rows.append({"set": name, "method": m, "views": V, "seed": int(s), "dice_global": g.loc[s, "dice_tol"],
                                 "dice_texture": r["dice_tol"], "threshold": thr[m][V]})
        print(f"  {m} done")
    df = pd.DataFrame(rows)
    df.to_csv(PROJECT_ROOT / "results/experiments_texture.csv", index=False)

    lines = ["### E9: texture-aware crack detection\n",
             f"Crack Dice (1-px tolerance), I0 = 1e4. Global = original detector (mu < t x mu_matrix); texture-aware = "
             f"mu < t x local matrix level (Gaussian scale {LOCAL_SIGMA} px, fixed in advance). Thresholds of both "
             "detectors tuned on val only; same reconstructions. p: paired Wilcoxon, texture vs global.\n"]
    for V in VIEWS:
        for st, title in [("test", "Standard test specimens (n = 20)")] + list(OOD_SETS.items()):
            d = df[(df.set == st) & (df.views == V)]
            if d.empty:
                continue
            lines += [f"\n#### {title} · {V} views\n", "| Method | Global | Texture-aware | Change | p |", "|---|---|---|---|---|"]
            for m in METHODS:
                x = d[d.method == m]
                if x.empty:
                    continue
                diff = x.dice_texture - x.dice_global
                p = wilcoxon(x.dice_texture, x.dice_global).pvalue if (diff != 0).any() else 1.0
                lines.append(f"| {LABEL[m]} | {x.dice_global.mean():.3f} | {x.dice_texture.mean():.3f} | "
                             f"{diff.mean():+.3f} | {p:.2g} |")
    text = "\n".join(lines) + "\n"
    (ensure_dir("results/tables") / "E9_texture.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
