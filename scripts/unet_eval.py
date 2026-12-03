"""Evaluate trained U-Net baselines on the same test settings as the other methods.

Crack-probability thresholds are tuned on val per view count (as for every
method). Results are appended to results/experiments_test.csv (resumable);
reconstructions (mu) and crack probability maps are saved for the figures.

Usage:
    python scripts/unet_eval.py --tags unet16 unet_mixed
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from physistruct.data import get_measurement, load_sample  # noqa: E402
from physistruct.metrics import evaluate_mask  # noqa: E402
from physistruct.unet import UNet  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, get_device, i0_tag, load_config, split_seeds  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unet_train import fbp_window  # noqa: E402

from physistruct.baselines import fbp  # noqa: E402

SETTINGS = [(8, 1e4), (16, 1e4), (32, 1e4), (64, 1e4), (16, 1e3), (16, 1e5), (16, None)]
THRESHOLDS = [round(float(t), 2) for t in np.arange(0.1, 0.91, 0.05)]


@torch.no_grad()
def predict(model, sample, V, I0, device, res):
    p, ang = get_measurement(sample, V, I0, device)
    x = fbp(p, ang, res, window=fbp_window(V)).clamp(-1, 3)[None, None]
    out = model(x)[0]
    return out[0].cpu().numpy(), torch.sigmoid(out[1]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["unet16", "unet_mixed"])
    ap.add_argument("--data-config", default="configs/default_2d.yaml")
    args = ap.parse_args()

    cfg = load_config(args.data_config)
    device = get_device()
    res = cfg["data"]["recon_res"]
    val = [load_sample(cfg, "val", s) for s in split_seeds(cfg, "val")]
    test = {s: load_sample(cfg, "test", s) for s in split_seeds(cfg, "test")}
    out_csv = PROJECT_ROOT / "results/experiments_test.csv"
    prev = pd.read_csv(out_csv, dtype={"I0": str})
    done = set(zip(prev.method, prev.views, prev.I0, prev.seed))
    thr_file = PROJECT_ROOT / "results/tune/unet_thresholds.yaml"
    thresholds = yaml.safe_load(thr_file.read_text()) if thr_file.exists() else {}

    for tag in args.tags:
        ckpt = PROJECT_ROOT / f"results/unet/{tag}.pt"
        if not ckpt.exists():
            print(f"skip {tag}: no checkpoint")
            continue
        model = UNet().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()

        thresholds.setdefault(tag, {})
        for V in sorted({v for v, _ in SETTINGS}):
            preds = [predict(model, s, V, 1e4, device, res) for s in val]
            score = {t: np.mean([evaluate_mask(mu, pr, s, cfg["eval"], t, fast=True)[0]["dice_tol"]
                                 for (mu, pr), s in zip(preds, val)]) for t in THRESHOLDS}
            thresholds[tag][V] = float(max(score, key=score.get))
            print(f"{tag} V={V:2d}: val threshold {thresholds[tag][V]:.2f}  val Dice_tol {max(score.values()):.3f}")

        rec_dir = ensure_dir(f"results/recons/test/{tag}")
        prob_dir = ensure_dir(f"results/recons/test/{tag}_prob")
        rows = []
        for V, I0 in SETTINGS:
            for seed, s in test.items():
                if (tag, V, i0_tag(I0), seed) in done:
                    continue
                mu, prob = predict(model, s, V, I0, device, res)
                m, _ = evaluate_mask(mu, prob, s, cfg["eval"], thresholds[tag][V])
                name = f"{seed}_v{V}_I{i0_tag(I0)}.npy"
                np.save(rec_dir / name, mu.astype(np.float16))
                np.save(prob_dir / name, prob.astype(np.float16))
                rows.append({"method": tag, "views": V, "I0": i0_tag(I0), "seed": seed, **m, "time_s": None})
            sub = [r for r in rows if r["views"] == V and r["I0"] == i0_tag(I0)]
            if sub:
                print(f"{tag} V={V:2d} I0={i0_tag(I0):>4}: test Dice_tol "
                      f"{np.mean([r['dice_tol'] for r in sub]):.3f}  PSNR {np.mean([r['psnr'] for r in sub]):.2f}")
        if rows:
            pd.DataFrame(rows).to_csv(out_csv, mode="a", index=False, header=False,
                                      columns=list(prev.columns))
    thr_file.write_text(yaml.safe_dump(thresholds), encoding="utf-8")


if __name__ == "__main__":
    main()
