"""Generate the synthetic 2D dataset: phantoms + clean sinograms for every view count.

Noise is not stored; it is added deterministically at load time
(physistruct.data.get_measurement), so every dose level is reproducible.

Usage:
    python scripts/make_dataset.py [--config configs/default_2d.yaml] [--splits val test]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.ct import forward_project, make_angles  # noqa: E402
from physistruct.data import sample_path  # noqa: E402
from physistruct.phantoms import generate_phantom_2d  # noqa: E402
from physistruct.utils import ensure_dir, get_device, load_config, split_seeds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default_2d.yaml")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ct = cfg["ct"]
    device = get_device()
    print(f"device: {device}")

    for split in args.splits:
        seeds = split_seeds(cfg, split)
        ensure_dir(sample_path(cfg, split, seeds[0]).parent)
        for seed in seeds:
            path = sample_path(cfg, split, seed)
            if path.exists() and not args.overwrite:
                print(f"[{split}] {path.name} exists, skipping")
                continue
            t0 = time.time()
            ph = generate_phantom_2d(seed, cfg)
            mu_hr = torch.from_numpy(ph["mu_hr"]).to(device)
            sinos = {}
            with torch.no_grad():
                for V in ct["views"]:
                    sino = forward_project(mu_hr, make_angles(V, device), ct["n_det"],
                                           ct["sim_samples"], sub_rays=ct["sim_sub_rays"])
                    sinos[f"sino_{V}"] = sino.cpu().numpy().astype(np.float32)
            np.savez_compressed(
                path, mu_hr=ph["mu_hr"].astype(np.float16), mu=ph["mu"],
                crack=ph["crack"], crack_labels=ph["crack_labels"],
                object=ph["object"], ignore=ph["ignore"],
                meta=json.dumps(ph["meta"]), **sinos)
            n_c = len(ph["meta"]["cracks"])
            print(f"[{split}] seed {seed}: {n_c} crack(s), "
                  f"{ph['crack'].sum()} crack px, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
