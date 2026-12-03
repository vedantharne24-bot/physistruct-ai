"""Evaluation: image quality, crack segmentation quality and crack geometry."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.metrics import structural_similarity
from skimage.morphology import remove_small_objects, skeletonize


def psnr(pred, gt, mask):
    mse = np.mean((pred[mask] - gt[mask]) ** 2)
    data_range = gt[mask].max() - gt[mask].min()
    return float(10 * np.log10(data_range ** 2 / max(mse, 1e-12)))


def ssim(pred, gt, mask):
    data_range = gt[mask].max() - gt[mask].min()
    _, smap = structural_similarity(gt, pred, data_range=data_range, full=True)
    return float(smap[mask].mean())


def eval_region(obj_mask, erode_px):
    return ndimage.binary_erosion(obj_mask, iterations=erode_px) if erode_px > 0 else obj_mask


LOCAL_SIGMA = 6.0   # px: wider than any crack (<= 3 px), narrower than the matrix texture (~16 px)


def _weighted_smooth(mu, w, sigma, fallback):
    w = w.astype(np.float32)
    num = ndimage.gaussian_filter(mu * w, sigma)
    den = ndimage.gaussian_filter(w, sigma)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-6), fallback)


def local_background(mu, region, mu_matrix=1.0, threshold=0.9, sigma=LOCAL_SIGMA, band=0.35):
    """Local matrix level around every pixel (texture-aware crack detection).

    A Gaussian-weighted mean of nearby matrix-like pixels (|mu - mu_matrix| < band * mu_matrix),
    computed twice: the second pass leaves out suspected crack pixels, so a crack does not
    pull its own reference down. For an untextured matrix this equals mu_matrix."""
    mu = np.asarray(mu, dtype=np.float32)
    w = region & (np.abs(mu - mu_matrix) < band * mu_matrix)
    bg = _weighted_smooth(mu, w, sigma, mu_matrix)
    suspected = ndimage.binary_dilation(mu < threshold * bg, iterations=1)
    return _weighted_smooth(mu, w & ~suspected, sigma, mu_matrix)


def segment_cracks(mu, region, mu_matrix=1.0, threshold=0.5, min_size=5, local_sigma=None):
    """Crack = voxels much less attenuating than the matrix, inside the specimen.

    local_sigma=None: compare with the global matrix value (the original detector).
    local_sigma=s:    compare with the local matrix level (texture-aware, 2D only)."""
    ref = mu_matrix if local_sigma is None else local_background(mu, region, mu_matrix, threshold, local_sigma)
    pred = (mu < threshold * ref) & region
    if min_size > 1:
        try:
            pred = remove_small_objects(pred, max_size=min_size - 1)   # skimage >= 0.26
        except TypeError:
            pred = remove_small_objects(pred, min_size=min_size)
    return pred


def _dilate(m, px):
    return ndimage.binary_dilation(m, iterations=px) if px > 0 else m


def crack_metrics(pred, gt, valid, tol=1):
    """Strict and tolerance-based overlap scores, restricted to `valid` pixels."""
    pred, gt = pred & valid, gt & valid
    tp = np.sum(pred & gt)
    n_pred, n_gt = pred.sum(), gt.sum()
    out = {
        "dice": 2 * tp / max(n_pred + n_gt, 1),
        "iou": tp / max(np.sum(pred | gt), 1),
        "precision": tp / max(n_pred, 1),
        "recall": tp / max(n_gt, 1),
    }
    p_tol = np.sum(pred & _dilate(gt, tol)) / max(n_pred, 1)
    r_tol = np.sum(gt & _dilate(pred, tol)) / max(n_gt, 1)
    out["precision_tol"] = p_tol
    out["recall_tol"] = r_tol
    out["dice_tol"] = 2 * p_tol * r_tol / max(p_tol + r_tol, 1e-12)
    return {k: float(v) for k, v in out.items()}


def chamfer(pred, gt):
    """Symmetric mean distance (px) between crack skeletons; nan if either is empty."""
    a = np.argwhere(skeletonize(pred))
    b = np.argwhere(skeletonize(gt))
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(0.5 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()))


def per_crack_detection(pred_crack, sample, eval_cfg, min_recall=0.5):
    """For each ground-truth crack: its width and the fraction of its pixels
    found (within tolerance). A crack counts as detected if that fraction is
    at least min_recall. Needs sample["crack_labels"]."""
    region = eval_region(sample["object"], eval_cfg["edge_erode_px"])
    valid = region & ~sample["ignore"]
    found = _dilate(pred_crack & valid, eval_cfg["tolerance_px"])
    out = []
    for i, c in enumerate(sample["meta"]["cracks"]):
        m = (sample["crack_labels"] == i + 1) & valid
        if m.sum() == 0:
            continue
        rec = float(np.sum(found & m) / m.sum())
        out.append({"crack": i, "width_px": c["width_px"], "n_px": int(m.sum()),
                    "recall_tol": rec, "detected": rec >= min_recall})
    return out


def evaluate_mask(mu_pred, crack_prob, sample, eval_cfg, threshold, fast=False):
    """Like evaluate(), for methods that predict a crack probability map directly
    (e.g. the supervised U-Net): crack = prob > threshold inside the eval region."""
    mu_pred = np.asarray(mu_pred, dtype=np.float32)
    gt, obj = sample["mu"], sample["object"]
    region = eval_region(obj, eval_cfg["edge_erode_px"])
    valid = region & ~sample["ignore"]
    pred = (np.asarray(crack_prob) > threshold) & region
    if eval_cfg["min_crack_size"] > 1:
        try:
            pred = remove_small_objects(pred, max_size=eval_cfg["min_crack_size"] - 1)
        except TypeError:
            pred = remove_small_objects(pred, min_size=eval_cfg["min_crack_size"])
    gt_crack = sample["crack"] & region
    m = {"psnr": psnr(mu_pred, gt, obj)}
    if not fast:
        m["ssim"] = ssim(mu_pred, gt, obj)
    m.update(crack_metrics(pred, gt_crack, valid, eval_cfg["tolerance_px"]))
    if not fast:
        m["chamfer_px"] = chamfer(pred & valid, gt_crack & valid)
    m["threshold"] = float(threshold)
    return m, pred


def evaluate(mu_pred, sample, eval_cfg, mu_matrix=1.0, threshold=None, fast=False, local_sigma=None):
    """All metrics for one reconstruction against one phantom sample.

    threshold overrides eval_cfg["crack_threshold"] (per-method tuned value).
    fast=True skips SSIM and Chamfer (used inside tuning loops).
    local_sigma: None = global crack detector; a number = texture-aware detector.
    """
    mu_pred = np.asarray(mu_pred, dtype=np.float32)
    gt, obj = sample["mu"], sample["object"]
    thr = eval_cfg["crack_threshold"] if threshold is None else threshold
    region = eval_region(obj, eval_cfg["edge_erode_px"])
    valid = region & ~sample["ignore"]
    pred_crack = segment_cracks(mu_pred, region, mu_matrix, thr, eval_cfg["min_crack_size"], local_sigma)
    gt_crack = sample["crack"] & region
    m = {"psnr": psnr(mu_pred, gt, obj)}
    if not fast:
        m["ssim"] = ssim(mu_pred, gt, obj)
    m.update(crack_metrics(pred_crack, gt_crack, valid, eval_cfg["tolerance_px"]))
    if not fast:
        m["chamfer_px"] = chamfer(pred_crack & valid, gt_crack & valid)
    m["threshold"] = float(thr)
    return m, pred_crack
