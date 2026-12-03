"""Report figures from results/experiments_<split>.csv and saved reconstructions.

  fig_views.png      crack Dice and PSNR vs number of views (E1)
  fig_noise.png      crack Dice vs photon dose (E2)
  fig_ablation.png   contribution of each physics component (E3)
  fig_detection.png  crack detection rate vs crack width (E5)
  fig_gallery.png    reconstructions of one test specimen, all methods and view counts

Usage:
    python scripts/make_figures.py [--split test] [--gallery-seed 2001]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
from physistruct.data import load_sample  # noqa: E402
from physistruct.metrics import eval_region, per_crack_detection, segment_cracks  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, load_config, split_seeds  # noqa: E402
from physistruct.viz import crack_zoom_box  # noqa: E402

# Chart chrome (light surface) and fixed per-method identity: a method keeps
# its color and marker in every figure.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
STYLE = {  # method: (label, color, marker)
    "physistruct": ("PhysiStruct (ours)", "#2a78d6", "o"),
    "plain_inr": ("Plain INR", "#eb6834", "s"),
    "sart_tv": ("SART+TV", "#1baf7a", "^"),
    "sart": ("SART", "#eda100", "D"),
    "fbp": ("FBP", "#e87ba4", "v"),
    "unet16": ("U-Net (16-view trained)", "#008300", "P"),
    "unet_mixed": ("U-Net (mixed-trained)", "#4a3aa7", "X"),
    "hybrid": ("PhysiStruct-Hybrid", "#e34948", "*"),
}
PROB_METHODS = {"unet16", "unet_mixed"}      # predict a crack probability map directly
ABLATIONS = [("physistruct", "Full model"), ("abl_mse", "MSE instead of Poisson"),
             ("abl_poisson_only", "Poisson only, no priors"),
             ("abl_no_sup", "No support prior"), ("abl_no_tv", "No TV prior"),
             ("abl_no_mat", "No material prior"), ("plain_inr", "No physics (plain INR)")]
MAIN = ["fbp", "sart", "sart_tv", "plain_inr", "unet16", "unet_mixed", "physistruct", "hybrid"]


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 8.5, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    })


def line_with_band(ax, x, g, key, method):
    label, color, marker = STYLE[method]
    mean, sem = g[key].mean(), g[key].sem()
    ax.fill_between(x, (mean - sem).values, (mean + sem).values, color=color, alpha=0.12, lw=0)
    ax.plot(x, mean.values, color=color, marker=marker, ms=7, mec=SURFACE, mew=1.5,
            label=label, zorder=3 if method == "physistruct" else 2)


def footnote(fig, n):
    fig.text(0.01, 0.01, f"Mean over {n} specimens; shaded band = ±1 standard error.",
             color=MUTED, fontsize=7.5, ha="left", va="bottom")


def fig_views(df, out):
    d = df[(df.I0 == "1e4") & df.method.isin(MAIN)]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (key, title, ylim) in zip(axes, [("dice_tol", "Crack detection (Dice, 1px tolerance)", (0, 1.02)),
                                            ("psnr", "Image quality (PSNR, dB)", None)]):
        for m in MAIN:
            g = d[d.method == m].groupby("views")
            if len(g):
                views = np.array(sorted(d[d.method == m].views.unique()))
                line_with_band(ax, views, g, key, m)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
        ax.set_xlabel("Number of X-ray views")
        ax.set_title(title)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].legend(loc="lower right")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    footnote(fig, d.seed.nunique())
    fig.savefig(out / "fig_views.png", dpi=200)
    plt.close(fig)


def fig_noise(df, out):
    d = df[(df.views == 16) & df.method.isin(MAIN)]
    order = ["1e3", "1e4", "1e5", "inf"]
    d = d[d.I0.isin(order)]
    if d.I0.nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for m in MAIN:
        dm = d[d.method == m]
        if dm.empty:
            continue
        doses = [o for o in order if o in set(dm.I0)]
        g = dm.groupby("I0")
        x = np.array([order.index(o) for o in doses])
        label, color, marker = STYLE[m]
        mean = g.dice_tol.mean().reindex(doses)
        sem = g.dice_tol.sem().reindex(doses)
        ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.12, lw=0)
        ax.plot(x, mean.values, color=color, marker=marker, ms=7, mec=SURFACE, mew=1.5, label=label)
    ax.set_xticks(range(4), ["10³\n(high noise)", "10⁴", "10⁵", "∞\n(noiseless)"])
    ax.set_xlabel("Photons per detector bin (I₀)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Crack detection vs dose, 16 views")
    ax.legend(loc="lower right")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    footnote(fig, d.seed.nunique())
    fig.savefig(out / "fig_noise.png", dpi=200)
    plt.close(fig)


def fig_ablation(df, out):
    d = df[(df.views == 16) & (df.I0 == "1e4")]
    rows = [(lab, d[d.method == m].dice_tol) for m, lab in ABLATIONS if (d.method == m).any()]
    if len(rows) < 3:
        return
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(rows) + 1))
    y = np.arange(len(rows))[::-1]
    means = [r[1].mean() for r in rows]
    stds = [r[1].std() for r in rows]
    ax.barh(y, means, height=0.5, color="#2a78d6", xerr=stds,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 0})
    for yi, mv in zip(y, means):
        ax.text(0.01, yi, f"{mv:.3f}", va="center", ha="left", color="white", fontsize=8.5,
                fontweight="bold")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Crack Dice (1px tolerance), 16 views, I₀ = 10⁴")
    ax.set_title("What each physics component contributes")
    fig.tight_layout()
    fig.savefig(out / "fig_ablation.png", dpi=200)
    plt.close(fig)


def detection_table(df, split, data_cfg, views_list=(8, 16)):
    rows = []
    samples = {}
    for (m, V, s), g in df[df.method.isin(MAIN) & (df.I0 == "1e4") & df.views.isin(views_list)] \
            .groupby(["method", "views", "seed"]):
        path = PROJECT_ROOT / f"results/recons/{split}/{m}/{s}_v{V}_I1e4.npy"
        if not path.exists():
            continue
        if s not in samples:
            samples[s] = load_sample(data_cfg, split, s)
        smp = samples[s]
        if "crack_labels" not in smp:
            return pd.DataFrame()
        region = eval_region(smp["object"], data_cfg["eval"]["edge_erode_px"])
        if m in PROB_METHODS:
            prob = np.load(PROJECT_ROOT / f"results/recons/{split}/{m}_prob/{s}_v{V}_I1e4.npy")
            pred = (prob.astype(np.float32) > float(g.threshold.iloc[0])) & region
        else:
            mu = np.load(path).astype(np.float32)
            pred = segment_cracks(mu, region, 1.0, float(g.threshold.iloc[0]),
                                  data_cfg["eval"]["min_crack_size"])
        for c in per_crack_detection(pred, smp, data_cfg["eval"]):
            rows.append({"method": m, "views": V, "seed": s, **c})
    return pd.DataFrame(rows)


def fig_detection(det, out):
    if det.empty:
        return
    views = sorted(det.views.unique())
    fig, axes = plt.subplots(1, len(views), figsize=(4.3 * len(views), 3.4), squeeze=False)
    for ax, V in zip(axes[0], views):
        d = det[det.views == V]
        for m in MAIN:
            dm = d[d.method == m]
            if dm.empty:
                continue
            rate = dm.groupby("width_px").detected.mean()
            label, color, marker = STYLE[m]
            ax.plot(rate.index, rate.values, color=color, marker=marker, ms=7, mec=SURFACE,
                    mew=1.5, label=label)
        n = d[d.method == MAIN[-1]].groupby("width_px").size()
        ax.set_xticks([1, 2, 3], [f"{w} px\n(n={n.get(w, 0)})" for w in [1, 2, 3]])
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Crack width")
        ax.set_title(f"Cracks detected, {V} views")
    axes[0][0].set_ylabel("Fraction of cracks found (≥50% of length)")
    axes[0][-1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_detection.png", dpi=200)
    plt.close(fig)


def fig_gallery(df, split, data_cfg, seed, out, views_list=(8, 16, 32)):
    smp = load_sample(data_cfg, split, seed)
    cols = ["gt"] + MAIN[::-1]
    views_list = [V for V in views_list
                  if (PROJECT_ROOT / f"results/recons/{split}/physistruct/{seed}_v{V}_I1e4.npy").exists()]
    if not views_list:
        return
    zoom = crack_zoom_box(smp["crack"], size=64)
    nrows = len(views_list) + 1
    fig, axes = plt.subplots(nrows, len(cols), figsize=(1.9 * len(cols), 1.95 * nrows))
    for r, V in enumerate(views_list + [16]):
        is_zoom = r == len(views_list)
        for c, m in enumerate(cols):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if m == "gt":
                img, title = smp["mu"], "Ground truth"
            else:
                path = PROJECT_ROOT / f"results/recons/{split}/{m}/{seed}_v{V}_I1e4.npy"
                if not path.exists():
                    continue
                img = np.load(path).astype(np.float32)
                row = df[(df.method == m) & (df.views == V) & (df.I0 == "1e4") & (df.seed == seed)]
                title = f"{STYLE[m][0].replace(' (ours)', '')}"
                if len(row):
                    title += f"\nDice {row.dice_tol.iloc[0]:.2f}"
            if is_zoom and zoom:
                r0, r1, c0, c1 = zoom
                img = img[r0:r1, c0:c1]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1.5, interpolation="nearest")
            if r == 0 or (m != "gt" and not is_zoom):
                ax.set_title(title, fontsize=7.5, fontweight="normal", loc="center")
            if c == 0:
                ax.set_ylabel("16 views, zoom" if is_zoom else f"{V} views", fontsize=8.5, color=INK2)
    fig.suptitle(f"Test specimen {seed}, I₀ = 10⁴", x=0.01, ha="left", fontsize=10,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig_gallery.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--data-config", default="configs/default_2d.yaml")
    ap.add_argument("--gallery-seed", type=int, default=None, help="default: 2nd phantom of the split")
    args = ap.parse_args()

    setup()
    data_cfg = load_config(args.data_config)
    df = pd.read_csv(PROJECT_ROOT / f"results/experiments_{args.split}.csv", dtype={"I0": str})
    df["I0"] = df["I0"].astype(str)
    out = ensure_dir(f"results/figs/{args.split}")

    fig_views(df, out)
    fig_noise(df, out)
    fig_ablation(df, out)
    det = detection_table(df, args.split, data_cfg)
    if not det.empty:
        det.to_csv(PROJECT_ROOT / f"results/detection_{args.split}.csv", index=False)
        print(det.groupby(["views", "method", "width_px"]).detected.mean().unstack().round(2))
    fig_detection(det, out)
    seed = args.gallery_seed or split_seeds(data_cfg, args.split)[1]
    fig_gallery(df, args.split, data_cfg, seed, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
