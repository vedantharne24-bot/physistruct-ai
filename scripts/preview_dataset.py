"""Save a preview figure of generated phantoms (Gate 2 visual check).

Usage:
    python scripts/preview_dataset.py [--split val] [--n 5]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.data import load_sample  # noqa: E402
from physistruct.utils import ensure_dir, load_config, split_seeds  # noqa: E402
from physistruct.viz import plot_phantoms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default_2d.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config(args.config)
    samples = [load_sample(cfg, args.split, s) for s in split_seeds(cfg, args.split)[:args.n]]
    out = ensure_dir("results/figs") / f"phantoms_{args.split}.png"
    plot_phantoms(samples, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
