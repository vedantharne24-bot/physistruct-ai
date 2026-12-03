"""Plotting helpers for phantoms, sinograms and reconstruction comparisons."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _off(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def crack_overlay(ax, mu, crack, title=None, vmax=1.5):
    ax.imshow(mu, cmap="gray", vmin=0, vmax=vmax)
    rgba = np.zeros(crack.shape + (4,))
    rgba[crack] = (0.89, 0.29, 0.29, 0.75)
    ax.imshow(rgba)
    if title:
        ax.set_title(title, fontsize=9)
    _off(ax)


def plot_phantoms(samples, path, views_key="sino_180"):
    """One row per phantom: attenuation | crack mask overlay | sinogram."""
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    axes = np.atleast_2d(axes)
    for r, s in enumerate(samples):
        seed = s["meta"]["seed"]
        axes[r, 0].imshow(s["mu"], cmap="gray", vmin=0, vmax=1.5)
        axes[r, 0].set_title(f"phantom {seed}: attenuation", fontsize=9)
        _off(axes[r, 0])
        widths = [c["width_px"] for c in s["meta"]["cracks"]]
        crack_overlay(axes[r, 1], s["mu"], s["crack"], f"cracks (widths {widths} px)")
        axes[r, 2].imshow(s[views_key].T, cmap="magma", aspect="auto")
        axes[r, 2].set_title(f"sinogram ({views_key.split('_')[1]} views)", fontsize=9)
        axes[r, 2].set_xlabel("view", fontsize=8)
        axes[r, 2].set_ylabel("detector", fontsize=8)
        axes[r, 2].tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(sample, recons, path, zoom=None, suptitle=None):
    """Ground truth + reconstructions in one row, with an optional zoom row.

    recons: list of (name, mu_image, crack_pred, metrics_dict_or_None)
    zoom:   (row0, row1, col0, col1) region at reconstruction resolution
    """
    cols = 1 + len(recons)
    rows = 3 if zoom else 2
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.6 * rows))
    axes = np.atleast_2d(axes)
    items = [("ground truth", sample["mu"], sample["crack"], None)] + list(recons)
    for c, (name, mu, pred, m) in enumerate(items):
        title = name if m is None else f"{name}\nPSNR {m['psnr']:.1f}  Dice {m['dice_tol']:.2f}"
        axes[0, c].imshow(mu, cmap="gray", vmin=0, vmax=1.5)
        axes[0, c].set_title(title, fontsize=8)
        _off(axes[0, c])
        crack_overlay(axes[1, c], mu, pred, "detected cracks" if m is not None else "true cracks")
        if zoom:
            r0, r1, c0, c1 = zoom
            axes[2, c].imshow(mu[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1.5,
                              interpolation="nearest")
            _off(axes[2, c])
            axes[0, c].add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False,
                                               ec="#EF9F27", lw=1))
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def crack_zoom_box(crack, size=64):
    """A size x size window centered where the crack pixels are densest."""
    from scipy import ndimage
    if not crack.any():
        return None
    density = ndimage.uniform_filter(crack.astype(np.float32), size=size // 2)
    r, c = np.unravel_index(np.argmax(density), crack.shape)
    H = crack.shape[0]
    r0 = int(np.clip(r - size // 2, 0, H - size))
    c0 = int(np.clip(c - size // 2, 0, H - size))
    return (r0, r0 + size, c0, c0 + size)
