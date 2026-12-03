"""Generate the supervised training set for the U-Net baseline.

2,000 specimens from the same phantom generator (seeds 10000-11999, disjoint
from val 1000-1004 and test 2000-2019). Stored as memory-mapped .npy arrays:
mu, crack, object at 256^2 and clean sinograms at 8/16/32 views. Noise is added
on the fly during training.

Usage:
    python scripts/unet_data.py [--n 2000] [--workers 16]
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.ct import forward_project, make_angles  # noqa: E402
from physistruct.phantoms import generate_phantom_2d  # noqa: E402
from physistruct.utils import ensure_dir, get_device, load_config  # noqa: E402

VIEWS = [8, 16, 32]
CFG = load_config("configs/default_2d.yaml")


def make(seed):
    ph = generate_phantom_2d(seed, CFG)
    return seed, ph["mu_hr"], ph["mu"], ph["crack"], ph["object"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--start", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out = ensure_dir("data/unet")
    res, ct = CFG["data"]["recon_res"], CFG["ct"]
    N = args.n
    mm = lambda name, shape, dt: np.lib.format.open_memmap(out / f"{name}.npy", "w+", dt, shape)  # noqa: E731
    mu_a = mm("mu", (N, res, res), np.float16)
    cr_a = mm("crack", (N, res, res), np.bool_)
    ob_a = mm("object", (N, res, res), np.bool_)
    sino_a = {V: mm(f"sino_{V}", (N, V, ct["n_det"]), np.float32) for V in VIEWS}
    device = get_device()
    angles = {V: make_angles(V, device) for V in VIEWS}

    t0 = time.time()
    seeds = list(range(args.start, args.start + N))
    with Pool(args.workers) as pool:
        for k, (seed, mu_hr, mu, crack, obj) in enumerate(pool.imap(make, seeds, chunksize=4)):
            i = seed - args.start
            mu_a[i], cr_a[i], ob_a[i] = mu.astype(np.float16), crack, obj
            with torch.no_grad():
                vol = torch.from_numpy(mu_hr).to(device)
                for V in VIEWS:
                    sino_a[V][i] = forward_project(vol, angles[V], ct["n_det"], ct["sim_samples"],
                                                   sub_rays=ct["sim_sub_rays"]).cpu().numpy()
            if (k + 1) % 100 == 0:
                el = time.time() - t0
                print(f"{k + 1}/{N}  {el / 60:.1f} min elapsed, ETA {el / (k + 1) * (N - k - 1) / 60:.1f} min",
                      flush=True)
    for a in [mu_a, cr_a, ob_a, *sino_a.values()]:
        a.flush()
    np.save(out / "seeds.npy", np.array(seeds))
    print(f"done: {N} specimens in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
