"""Reconstruct one specimen with an INR.

Usage:
    python scripts/train_inr.py --config configs/physistruct_2d.yaml --seed 1001 --views 16 --I0 1e4
    python scripts/train_inr.py --config configs/inr_grid_2d.yaml --seed 1000 --views 180 --I0 none
    python scripts/train_inr.py --config configs/physistruct_2d.yaml --views 16 --I0 1e4 --set loss.w_tv=3e-6

Outputs go to results/runs/<tag>/<split>_<seed>_v<views>_I<dose>/:
metrics.json, history.json, config.json, mu.npy and a comparison figure.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.runner import apply_overrides, parse_i0, run_one  # noqa: E402
from physistruct.utils import ensure_dir, get_device, i0_tag, load_config  # noqa: E402
from physistruct.viz import crack_zoom_box, plot_comparison  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/physistruct_2d.yaml")
    ap.add_argument("--data-config", default="configs/default_2d.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=1000, help="phantom seed")
    ap.add_argument("--views", type=int, default=16)
    ap.add_argument("--I0", default="1e4")
    ap.add_argument("--threshold", type=float, default=None,
                    help="crack threshold (default: tuned value in the config, else 0.5)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tensorboard", action="store_true")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    data_cfg = load_config(args.data_config)
    device = get_device()
    I0 = parse_i0(args.I0)
    thr = args.threshold if args.threshold is not None else cfg.get("eval", {}).get("threshold")
    tag = args.tag or Path(args.config).stem
    name = f"{args.split}_{args.seed}_v{args.views}_I{i0_tag(I0)}"
    out_dir = ensure_dir(f"results/runs/{tag}/{name}")

    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(ensure_dir(f"results/tb/{tag}/{name}")))

    print(f"[{tag}] {name} on {device}")
    m, mu, pred, _, sample = run_one(cfg, data_cfg, args.split, args.seed, args.views, I0,
                                     device, out_dir, thr, verbose=True, writer=writer)
    print("  " + "  ".join(f"{k} {v:.4g}" for k, v in m.items()))
    plot_comparison(sample, [(tag, mu, pred, m)], out_dir / "comparison.png",
                    zoom=crack_zoom_box(sample["crack"]),
                    suptitle=f"{name} ({m['time_s']:.0f}s)")
    print(f"  saved {out_dir}")


if __name__ == "__main__":
    main()
