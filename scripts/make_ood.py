"""Generate the E8 distribution-shift test sets (configs/ood_2d.yaml).

Usage:
    python scripts/make_ood.py
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from physistruct.ct import forward_project, make_angles  # noqa: E402
from physistruct.phantoms import generate_phantom_2d  # noqa: E402
from physistruct.utils import ensure_dir, get_device, load_config  # noqa: E402


def set_config(base, ood, name):
    """default_2d config with the overrides of one distribution-shift set."""
    cfg = copy.deepcopy(base)
    spec = ood["sets"][name]
    cfg["phantom"].update(spec.get("phantom", {}))
    cfg["data"].update(spec.get("data", {}))
    cfg["data"]["root"] = ood["root"]
    cfg["splits"] = {name: spec["seeds"]}
    return cfg


def main():
    base = load_config("configs/default_2d.yaml")
    ood = load_config("configs/ood_2d.yaml")
    device = get_device()
    ct = base["ct"]
    for name, spec in ood["sets"].items():
        cfg = set_config(base, ood, name)
        out = ensure_dir(Path(ood["root"]) / name)
        for seed in range(spec["seeds"]["start"], spec["seeds"]["start"] + spec["seeds"]["count"]):
            path = out / f"phantom_{seed}.npz"
            if path.exists():
                continue
            ph = generate_phantom_2d(seed, cfg)
            sinos = {}
            with torch.no_grad():
                vol = torch.from_numpy(ph["mu_hr"]).to(device)
                for V in ood["views"]:
                    sinos[f"sino_{V}"] = forward_project(vol, make_angles(V, device), ct["n_det"], ct["sim_samples"],
                                                         sub_rays=ct["sim_sub_rays"]).cpu().numpy().astype(np.float32)
            meta = dict(ph["meta"], ood_set=name, mu_matrix=cfg["phantom"]["mu_matrix"])
            np.savez_compressed(path, mu=ph["mu"], crack=ph["crack"], crack_labels=ph["crack_labels"],
                                object=ph["object"], ignore=ph["ignore"], meta=json.dumps(meta), **sinos)
            print(f"[{name}] seed {seed}: {len(ph['meta']['cracks'])} cracks, {ph['crack'].sum()} crack px", flush=True)


if __name__ == "__main__":
    main()
