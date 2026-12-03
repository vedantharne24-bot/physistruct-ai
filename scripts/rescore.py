"""Re-evaluate saved test reconstructions with the current tuned thresholds.

Use after tuning new thresholds on val (e.g. per view count for the INR
methods): metrics in results/experiments_<split>.csv are recomputed from the
saved reconstructions in results/recons/<split>/, without refitting anything.
The previous CSV is kept as a backup.

Usage:
    python scripts/rescore.py [--split test] [--methods plain_inr physistruct]
"""

import argparse
import shutil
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
from physistruct.utils import PROJECT_ROOT, load_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiments import baseline_settings, inr_threshold, load_yaml  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--exp-config", default="configs/experiments_2d.yaml")
    ap.add_argument("--data-config", default="configs/default_2d.yaml")
    args = ap.parse_args()

    exp_cfg = load_yaml(args.exp_config)
    data_cfg = load_config(args.data_config)
    tuned_b = load_yaml("configs/baselines_tuned.yaml")
    csv = PROJECT_ROOT / f"results/experiments_{args.split}.csv"
    df = pd.read_csv(csv, dtype={"I0": str})
    shutil.copy(csv, csv.with_suffix(".bak.csv"))

    samples, changed = {}, 0
    for i, row in df.iterrows():
        m = row.method
        if args.methods and m not in args.methods:
            continue
        spec = exp_cfg["methods"][m]
        V = int(row.views)
        if "baseline" in spec:
            thr = baseline_settings(tuned_b, spec["baseline"], V)[1]
        else:
            thr, tuned = inr_threshold(spec, m, V)
            if not tuned:
                continue
        if abs(thr - row.threshold) < 1e-9:
            continue
        rec = PROJECT_ROOT / f"results/recons/{args.split}/{m}/{row.seed}_v{V}_I{row.I0}.npy"
        if not rec.exists():
            continue
        s = int(row.seed)
        if s not in samples:
            samples[s] = load_sample(data_cfg, args.split, s)
        metrics, _ = evaluate(np.load(rec).astype(np.float32), samples[s], data_cfg["eval"], threshold=thr)
        for k, v in metrics.items():
            df.at[i, k] = v
        changed += 1
    df.to_csv(csv, index=False)
    print(f"re-scored {changed} rows (backup: {csv.with_suffix('.bak.csv').name})")


if __name__ == "__main__":
    main()
