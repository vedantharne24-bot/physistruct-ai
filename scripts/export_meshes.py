"""Export 3D crack surfaces as .glb meshes for the demo's 3D viewer.

For each 3D test specimen: the ground-truth cracks (red) and the PhysiStruct
cracks colored by per-vertex distance to the true crack surface (green = close,
amber = 3+ voxels away), each inside a translucent specimen cylinder.

Usage:
    python scripts/export_meshes.py [--views 16] [--method physistruct]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physistruct.data import load_sample  # noqa: E402
from physistruct.metrics import eval_region, segment_cracks  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, load_config, split_seeds  # noqa: E402

RED = np.array([226, 75, 74, 255], dtype=np.uint8)
GREEN = np.array([29, 158, 117], dtype=np.float32)
AMBER = np.array([239, 159, 39], dtype=np.float32)


def surface(mask, res):
    """Smooth iso-surface of a binary mask, in [-1, 1]^3 world coordinates (x, y, z)."""
    if mask.sum() < 10:
        return None
    vol = ndimage.gaussian_filter(mask.astype(np.float32), 0.8)
    verts, faces, _, _ = marching_cubes(vol, level=0.3)
    zyx = -1.0 + (2.0 * verts + 1.0) / res
    return trimesh.Trimesh(vertices=zyx[:, ::-1], faces=faces[:, ::-1], process=False), verts


# glTF viewers use +Y as "up"; our specimen axis is +Z, so stand it upright.
Z_TO_Y = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])


def export(meshes, path):
    scene = trimesh.Scene(meshes)
    scene.apply_transform(Z_TO_Y)
    scene.export(path)


def specimen_shell(R, H):
    cyl = trimesh.creation.cylinder(radius=R, height=2 * H, sections=64)
    cyl.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[0.6, 0.6, 0.58, 0.12], alphaMode="BLEND", doubleSided=True))
    return cyl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-config", default="configs/default_3d.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--views", type=int, default=16)
    ap.add_argument("--method", default="physistruct")
    args = ap.parse_args()

    cfg = load_config(args.data_config)
    res = cfg["data"]["recon_res"]
    R, H = cfg["data"]["object_radius"], cfg["data"]["object_half_height"]
    with open(PROJECT_ROOT / "configs/thresholds_3d.yaml") as f:
        thr = yaml.safe_load(f)[args.method]
    if isinstance(thr, dict):                           # per-view thresholds
        thr = thr.get(args.views, thr[min(thr, key=lambda k: abs(int(k) - args.views))])
    out = ensure_dir("results/meshes")

    for seed in split_seeds(cfg, args.split):
        path = PROJECT_ROOT / f"results/recons3d/{args.split}/{args.method}/{seed}_v{args.views}_I1e4.npy"
        if not path.exists():
            continue
        smp = load_sample(cfg, args.split, seed)
        region = eval_region(smp["object"], cfg["eval"]["edge_erode_px"])
        gt = smp["crack"] & region
        pred = segment_cracks(np.load(path).astype(np.float32), region, 1.0, thr,
                              cfg["eval"]["min_crack_size"]) & ~smp["ignore"]
        name = f"specimen{seed}_v{args.views}"

        g = surface(gt, res)
        if g is None:
            continue
        gmesh, _ = g
        gmesh.visual.vertex_colors = np.tile(RED, (len(gmesh.vertices), 1))
        export([specimen_shell(R, H), gmesh], out / f"{name}_gt.glb")

        p = surface(pred, res)
        if p is not None:
            pmesh, pverts = p
            dist, _ = cKDTree(np.argwhere(gt)).query(pverts)          # in voxels
            w = np.clip(dist / 3.0, 0, 1)[:, None]
            rgb = (1 - w) * GREEN + w * AMBER
            pmesh.visual.vertex_colors = np.concatenate(
                [rgb, np.full((len(rgb), 1), 255)], 1).astype(np.uint8)
            export([specimen_shell(R, H), pmesh], out / f"{name}_{args.method}.glb")
            print(f"{name}: GT {len(gmesh.faces)} faces, prediction {len(pmesh.faces)} faces, "
                  f"median vertex error {np.median(dist):.2f} voxels")


if __name__ == "__main__":
    main()
