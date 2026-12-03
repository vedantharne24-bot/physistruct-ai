"""E8 follow-up: threshold-free crack separability on the OOD sets (16 views).

For each method it reports, averaged over the set
  contrast   (median matrix mu - median crack mu) / mu_matrix
  matrix std std of mu over clean matrix pixels / mu_matrix (texture + artefacts)
  CNR        contrast / matrix std
  AUC        probability that a crack pixel is darker than a matrix pixel
             (threshold-free; 1 = perfectly separable)

Usage:
    python scripts/ood_contrast.py
Writes results/tables/E8_ood_contrast.md
"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from physistruct.data import load_sample  # noqa: E402
from physistruct.metrics import eval_region  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, load_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_ood import set_config  # noqa: E402

METHODS = ["gt", "fbp", "sart", "sart_tv", "plain_inr", "unet_mixed", "physistruct", "hybrid"]
SETS = {"networks": range(5000, 5010), "material": range(5100, 5110), "square": range(5200, 5210)}
V = 16


def main():
    base = load_config("configs/default_2d.yaml")
    ood = load_config("configs/ood_2d.yaml")
    lines = ["### E8 follow-up: threshold-free crack separability (16 views)\n",
             "gt = ground truth at reconstruction resolution. AUC = P(crack pixel darker than matrix pixel).\n"]
    for name, seeds in SETS.items():
        cfg = set_config(base, ood, name)
        lines += [f"\n#### {name} (n = {len(seeds)})\n",
                  "| Method | Crack contrast | Matrix std | CNR | AUC |", "|---|---|---|---|---|"]
        for m in METHODS:
            con, spr, auc = [], [], []
            for s in seeds:
                smp = load_sample(cfg, name, s)
                mm = float(smp["meta"].get("mu_matrix", 1.0))
                mu = smp["mu"] if m == "gt" else np.load(
                    PROJECT_ROOT / f"results/recons/ood/{name}/{m}/{s}_v{V}.npy").astype(np.float32)
                region = eval_region(smp["object"], cfg["eval"]["edge_erode_px"]) & ~smp["ignore"]
                crack = smp["crack"] & region
                matrix = (region & ~ndimage.binary_dilation(smp["crack"], iterations=2)
                          & (np.abs(smp["mu"] - mm) < 0.2 * mm))
                c, x = mu[crack], mu[matrix]
                con.append((np.median(x) - np.median(c)) / mm)
                spr.append(np.std(x) / mm)
                auc.append(mannwhitneyu(-c, -x).statistic / (c.size * x.size))
            lines.append(f"| {m} | {np.mean(con):.3f} | {np.mean(spr):.3f} | "
                         f"{np.mean(con) / np.mean(spr):.1f} | {np.mean(auc):.3f} |")
    text = "\n".join(lines) + "\n"
    (ensure_dir("results/tables") / "E8_ood_contrast.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
