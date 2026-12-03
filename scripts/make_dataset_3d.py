"""Generate the synthetic 3D dataset: specimens + clean projection stacks.

Only the reconstruction-resolution arrays are stored (the 256^3 ground truth is
used for simulation and discarded). Noise is added at load time, as in 2D.

Usage:
    python scripts/make_dataset_3d.py [--splits val test]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.ct import forward_project_3d, make_angles  # noqa: E402
from physistruct.data import sample_path  # noqa: E402
from physistruct.phantoms3d import generate_phantom_3d  # noqa: E402
from physistruct.utils import ensure_dir, get_device, load_config, split_seeds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default_3d.yaml")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ct = cfg["ct"]
    device = get_device()
    for split in args.splits:
        seeds = split_seeds(cfg, split)
        ensure_dir(sample_path(cfg, split, seeds[0]).parent)
        for seed in seeds:
            path = sample_path(cfg, split, seed)
            if path.exists() and not args.overwrite:
                print(f"[{split}] {path.name} exists, skipping")
                continue
            t0 = time.time()
            ph = generate_phantom_3d(seed, cfg)
            vol = torch.from_numpy(ph.pop("mu_hr")).to(device)
            sinos = {}
            with torch.no_grad():
                for V in ct["views"]:
                    p = forward_project_3d(vol, make_angles(V, device), ct["n_det"], ct["n_rows"],
                                           ct["sim_samples"], sub_rays=ct["sim_sub_rays"])
                    sinos[f"sino_{V}"] = p.cpu().numpy().astype(np.float32)
            del vol
            torch.cuda.empty_cache()
            np.savez_compressed(path, mu=ph["mu"], crack=ph["crack"],
                                crack_labels=ph["crack_labels"], object=ph["object"],
                                ignore=ph["ignore"], meta=json.dumps(ph["meta"]), **sinos)
            print(f"[{split}] seed {seed}: {len(ph['meta']['cracks'])} crack(s), "
                  f"{ph['crack'].sum()} crack voxels, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
