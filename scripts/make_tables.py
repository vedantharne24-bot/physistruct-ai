"""Summary tables for the experiments (markdown), with significance tests.

For each experiment: mean +- std over test phantoms per method and setting,
best value in bold, and a paired Wilcoxon signed-rank test of PhysiStruct
against every other method on tolerance-Dice (* p < 0.05, ** p < 0.01).

Usage:
    python scripts/make_tables.py [--split test]
Writes results/tables/<experiment>.md
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
from physistruct.utils import PROJECT_ROOT, ensure_dir, i0_tag  # noqa: E402

METRICS = [("dice_tol", "Dice (1px tol.)", True), ("dice", "Dice (strict)", True),
           ("psnr", "PSNR (dB)", True), ("ssim", "SSIM", True),
           ("chamfer_px", "Chamfer (px)", False)]
LABELS = {"fbp": "FBP", "sart": "SART", "sart_tv": "SART+TV", "plain_inr": "Plain INR",
          "physistruct": "**PhysiStruct**", "unet16": "U-Net (trained at 16 views)",
          "unet_mixed": "U-Net (trained on mixed settings)",
          "hybrid": "**PhysiStruct-Hybrid** (U-Net prior + physics)", "abl_no_tv": "PhysiStruct − TV",
          "abl_no_mat": "PhysiStruct − material prior", "abl_no_sup": "PhysiStruct − support",
          "abl_mse": "PhysiStruct, MSE instead of Poisson",
          "abl_poisson_only": "Poisson data term only (no priors)",
          "enc_fourier5": "Fourier features σ=5 (+ physics)",
          "enc_fourier10": "Fourier features σ=10 (+ physics)",
          "enc_siren": "SIREN (+ physics)",
          "phys_seed1": "PhysiStruct, seed 1", "phys_seed2": "PhysiStruct, seed 2"}
REF = "physistruct"


def stars(p):
    return "**" if p < 0.01 else ("*" if p < 0.05 else "")


def setting_label(views, I0):
    dose = "noiseless" if I0 == "inf" else f"I0={I0}"
    return f"{views} views, {dose}"


def table_for(df, methods, settings):
    lines = []
    for views, I0 in settings:
        sub = df[(df.views == views) & (df.I0 == I0)]
        if sub.empty:
            continue
        lines += [f"\n#### {setting_label(views, I0)}  (n = {sub.seed.nunique()} phantoms)\n",
                  "| Method | " + " | ".join(m[1] for m in METRICS) + " | p vs PhysiStruct |",
                  "|---|" + "---|" * (len(METRICS) + 1)]
        means = {m: sub[sub.method == m] for m in methods}
        best = {}
        for key, _, higher in METRICS:
            vals = {m: g[key].mean() for m, g in means.items() if len(g)}
            best[key] = (max if higher else min)(vals, key=vals.get) if vals else None
        ref = means.get(REF)
        for m in methods:
            g = means[m]
            if g.empty:
                continue
            cells = []
            for key, _, _ in METRICS:
                v = g[key].dropna()
                txt = f"{v.mean():.3f} ± {v.std():.3f}" if key != "psnr" else f"{v.mean():.2f} ± {v.std():.2f}"
                cells.append(f"**{txt}**" if best[key] == m else txt)
            pcell = "–"
            if ref is not None and m != REF and len(ref):
                pair = ref.merge(g, on="seed", suffixes=("_r", "_m"))
                if len(pair) >= 5 and not np.allclose(pair.dice_tol_r, pair.dice_tol_m):
                    p = wilcoxon(pair.dice_tol_r, pair.dice_tol_m).pvalue
                    pcell = f"{p:.3g} {stars(p)}"
            lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(cells) + f" | {pcell} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--exp-config", default="configs/experiments_2d.yaml")
    args = ap.parse_args()

    df = pd.read_csv(PROJECT_ROOT / f"results/experiments_{args.split}.csv", dtype={"I0": str})
    df["I0"] = df["I0"].astype(str)
    with open(PROJECT_ROOT / args.exp_config) as f:
        exps = yaml.safe_load(f)["experiments"]
    out_dir = ensure_dir("results/tables")
    for name, spec in exps.items():
        settings = [(v, i0_tag(None if i is None else float(i))) for v in spec["views"] for i in spec["I0"]]
        body = table_for(df, spec["methods"], settings)
        if not body:
            continue
        text = (f"### {name} ({args.split} split)\n\nMean ± std over phantoms; best in bold. "
                f"p: paired Wilcoxon signed-rank test on Dice (1px tol.) vs PhysiStruct "
                f"(* p < 0.05, ** p < 0.01).\n{body}\n")
        (out_dir / f"{name}.md").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
