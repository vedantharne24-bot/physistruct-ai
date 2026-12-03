"""E10: how accurately does the automatic crack report measure the cracks?

For every test specimen, the crack report (physistruct.report.crack_report) is computed from
each method's detected crack map and from the ground-truth crack map, and compared:
  count       number of cracks found vs true number (exact match rate, mean absolute error)
  length      total crack length, relative error |L_found - L_true| / L_true
Crack maps come from the protocol detectors (global threshold, val-tuned) and saved reconstructions.

Usage:
    python scripts/crack_report_eval.py
Writes results/crack_reports.csv and results/tables/E10_crack_report.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from physistruct.data import load_sample  # noqa: E402
from physistruct.metrics import eval_region, evaluate, evaluate_mask  # noqa: E402
from physistruct.report import crack_report  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, load_config, split_seeds  # noqa: E402

METHODS = {"fbp": "FBP", "sart_tv": "SART+TV", "unet_mixed": "U-Net (mixed)", "physistruct": "PhysiStruct",
           "hybrid": "PhysiStruct-Hybrid"}
VIEWS = [16, 8]


def main():
    cfg = load_config("configs/default_2d.yaml")
    fov = float(cfg.get("report", {}).get("field_of_view_mm", 20.0))
    test = pd.read_csv(PROJECT_ROOT / "results/experiments_test.csv", dtype={"I0": str})
    unet_thr = yaml.safe_load((PROJECT_ROOT / "results/tune/unet_thresholds.yaml").read_text())
    rows = []
    for s in split_seeds(cfg, "test"):
        smp = load_sample(cfg, "test", s)
        region = eval_region(smp["object"], cfg["eval"]["edge_erode_px"])
        valid = region & ~smp["ignore"]
        true = crack_report(smp["crack"] & valid, fov)
        for m in METHODS:
            for V in VIEWS:
                f = PROJECT_ROOT / f"results/recons/test/{m}/{s}_v{V}_I1e4.npy"
                if not f.exists():
                    continue
                mu = np.load(f).astype(np.float32)
                if m.startswith("unet"):
                    prob = np.load(PROJECT_ROOT / f"results/recons/test/{m}_prob/{s}_v{V}_I1e4.npy").astype(np.float32)
                    _, pred = evaluate_mask(mu, prob, smp, cfg["eval"], unet_thr[m][V], fast=True)
                else:
                    thr = float(test[(test.method == m) & (test.views == V) & (test.I0 == "1e4") & (test.seed == s)].threshold.iloc[0])
                    _, pred = evaluate(mu, smp, cfg["eval"], threshold=thr, fast=True)
                found = crack_report(pred & valid, fov)
                rows.append({"method": m, "views": V, "seed": s, "n_true": true["n_cracks"], "n_found": found["n_cracks"],
                             "len_true_mm": true["total_length_mm"], "len_found_mm": found["total_length_mm"]})
    df = pd.DataFrame(rows)
    df["count_ok"] = df.n_found == df.n_true
    df["count_err"] = (df.n_found - df.n_true).abs()
    df["len_rel_err"] = (df.len_found_mm - df.len_true_mm).abs() / df.len_true_mm
    df.to_csv(PROJECT_ROOT / "results/crack_reports.csv", index=False)

    lines = ["### E10: accuracy of the automatic crack report (test, n = 20, I0 = 1e4)\n",
             f"Field of view {fov:.0f} mm ({fov / 256:.3f} mm per pixel). Count: share of specimens with exactly the "
             "right number of cracks, and mean absolute count error. Length: median relative error of the total crack length.\n"]
    for V in VIEWS:
        lines += [f"\n#### {V} views\n", "| Method | Right count | Count error | Length error (median) | Length error (mean) |",
                  "|---|---|---|---|---|"]
        for m, lab in METHODS.items():
            d = df[(df.method == m) & (df.views == V)]
            if d.empty:
                continue
            lines.append(f"| {lab} | {d.count_ok.mean() * 100:.0f}% | {d.count_err.mean():.2f} | "
                         f"{d.len_rel_err.median() * 100:.0f}% | {d.len_rel_err.mean() * 100:.0f}% |")
    t = df[(df.method == "physistruct") & (df.views == 16)]
    lines.append(f"\nGround truth: {t.n_true.sum()} cracks in 20 specimens, total length "
                 f"{t.len_true_mm.sum():.0f} mm (mean {t.len_true_mm.mean():.1f} mm per specimen).")
    text = "\n".join(lines) + "\n"
    (ensure_dir("results/tables") / "E10_crack_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
