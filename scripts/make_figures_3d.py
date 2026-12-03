"""3D report figures and table.

  fig_3d_surfaces.png   true vs reconstructed crack surfaces (colored by error)
  fig_3d_slices.png     orthogonal slices through the crack region, all methods
  tables/E7_3d.md       3D results table

Usage:
    python scripts/make_figures_3d.py [--seed 4000] [--views 8]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from skimage.measure import marching_cubes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
from physistruct.data import load_sample  # noqa: E402
from physistruct.metrics import eval_region, segment_cracks  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, load_config  # noqa: E402

LABELS = {"fbp": "FBP", "sart": "SART", "sart_tv": "SART+TV", "plain_inr": "Plain INR",
          "physistruct": "PhysiStruct (ours)"}
ORDER = ["fbp", "sart", "sart_tv", "plain_inr", "physistruct"]
SURFACE, INK2, MUTED = "#fcfcfb", "#52514e", "#898781"


def thr_for(thresholds, m, V):
    t = thresholds[m]
    return t.get(V, t[min(t, key=lambda k: abs(int(k) - V))]) if isinstance(t, dict) else t


def mesh(mask):
    vol = ndimage.gaussian_filter(mask.astype(np.float32), 0.8)
    v, f, _, _ = marching_cubes(vol, level=0.3)
    return v, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-config", default="configs/default_3d.yaml")
    ap.add_argument("--seed", type=int, default=4000)
    ap.add_argument("--views", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(args.data_config)
    with open(PROJECT_ROOT / "configs/thresholds_3d.yaml") as f:
        thresholds = yaml.safe_load(f)
    out = ensure_dir("results/figs/test3d")
    plt.rcParams.update({"figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})
    smp = load_sample(cfg, "test", args.seed)
    region = eval_region(smp["object"], cfg["eval"]["edge_erode_px"])
    gt = smp["crack"] & region

    # --- surfaces: ground truth and PhysiStruct colored by distance to the truth
    recs = {m: np.load(PROJECT_ROOT / f"results/recons3d/test/{m}/{args.seed}_v{args.views}_I1e4.npy")
            .astype(np.float32) for m in ORDER
            if (PROJECT_ROOT / f"results/recons3d/test/{m}/{args.seed}_v{args.views}_I1e4.npy").exists()}
    fig = plt.figure(figsize=(12, 4.2))
    panels = [("Ground truth", gt, None), ("SART+TV", None, "sart_tv"), ("PhysiStruct (ours)", None, "physistruct")]
    tree = cKDTree(np.argwhere(gt))
    for i, (title, mask, m) in enumerate(panels):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        if m is not None:
            if m not in recs:
                continue
            mask = segment_cracks(recs[m], region, 1.0, thr_for(thresholds, m, args.views),
                                  cfg["eval"]["min_crack_size"]) & ~smp["ignore"]
        v, f = mesh(mask)
        if m is None:
            colors = np.tile([0.89, 0.29, 0.29, 1.0], (len(f), 1))
        else:
            d = tree.query(v[f].mean(1))[0]
            w = np.clip(d / 3.0, 0, 1)[:, None]
            colors = np.concatenate([(1 - w) * np.array([0.11, 0.62, 0.46]) + w * np.array([0.94, 0.62, 0.15]),
                                     np.ones((len(f), 1))], 1)
            title += f"\nmedian error {np.median(tree.query(v)[0]):.1f} voxels"
        ax.plot_trisurf(v[:, 2], v[:, 1], v[:, 0], triangles=f, color="white", linewidth=0,
                        antialiased=False, shade=True).set_facecolors(colors)
        lo, hi = np.argwhere(gt).min(0) - 6, np.argwhere(gt).max(0) + 6
        c, half = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(c[2] - half, c[2] + half), ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_zlim(c[0] - half, c[0] + half)
        ax.set_box_aspect((1, 1, 1))
        ax.set_facecolor(SURFACE)
        ax.view_init(elev=22, azim=-60)
        ax.set_axis_off()
        ax.set_title(title, fontsize=9, color="#0b0b0b")
    fig.suptitle(f"3D test specimen {args.seed}: crack surfaces from {args.views} X-ray views "
                 f"(green = within 1 voxel of the truth, amber = 3+ voxels off)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig_3d_surfaces.png", dpi=180)
    plt.close(fig)

    # --- orthogonal slices through the densest crack region
    z = int(np.argmax(gt.sum((1, 2))))
    y = int(np.argmax(gt.sum((0, 2))))
    cols = [("Ground truth", smp["mu"])] + [(LABELS[m], recs[m]) for m in ORDER if m in recs]
    fig, axes = plt.subplots(2, len(cols), figsize=(2.3 * len(cols), 4.8))
    for c, (name, vol) in enumerate(cols):
        axes[0, c].imshow(vol[z], cmap="gray", vmin=0, vmax=1.5)
        axes[1, c].imshow(vol[:, y, :], cmap="gray", vmin=0, vmax=1.5, origin="lower")
        axes[0, c].set_title(name, fontsize=8.5)
        for a in axes[:, c]:
            a.set_xticks([]), a.set_yticks([])
    axes[0, 0].set_ylabel(f"xy-slice z={z}", color=INK2)
    axes[1, 0].set_ylabel(f"xz-slice y={y}", color=INK2)
    fig.suptitle(f"3D test specimen {args.seed}, {args.views} views, I₀ = 10⁴", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig_3d_slices.png", dpi=180)
    plt.close(fig)

    # --- table
    df = pd.read_csv(PROJECT_ROOT / "results/experiments3d_test.csv", dtype={"I0": str})
    lines = [f"### E7_3d (3D test split, n = {df.seed.nunique()} specimens, I0=1e4)\n",
             "Mean ± std; crack thresholds tuned per method and view count on 3D val.\n"]
    for V in sorted(df.views.unique()):
        d = df[df.views == V]
        lines += [f"\n#### {V} views\n", "| Method | Dice (1px tol.) | Dice (strict) | PSNR (dB) | SSIM |",
                  "|---|---|---|---|---|"]
        for m in ORDER:
            g = d[d.method == m]
            if g.empty:
                continue
            cells = [f"{g[k].mean():.3f} ± {g[k].std():.3f}" for k in ("dice_tol", "dice")]
            cells += [f"{g.psnr.mean():.2f} ± {g.psnr.std():.2f}", f"{g.ssim.mean():.3f} ± {g.ssim.std():.3f}"]
            lines.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
    (ensure_dir("results/tables") / "E7_3d.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"figures in {out}, table results/tables/E7_3d.md")


if __name__ == "__main__":
    main()
