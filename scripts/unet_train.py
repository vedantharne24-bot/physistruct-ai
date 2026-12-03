"""Train the supervised U-Net baseline (FBPConvNet-style) on the synthetic set.

Every step draws fresh Poisson noise, reconstructs the batch with FBP and
applies a random rotation/flip. These are physically consistent: for V evenly
spaced angles over [0, pi) with V divisible by 2, the view set is invariant
under 90-degree rotation and mirroring.

Variants:
  --views 16 --I0 1e4          trained for one acquisition setting (U-Net-16)
  --views mixed --I0 mixed     trained over 8/16/32 views and doses 1e3/1e4/1e5

Usage:
    python scripts/unet_train.py --views 16 --I0 1e4 --tag unet16
    python scripts/unet_train.py --views mixed --I0 mixed --tag unet_mixed
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from physistruct.baselines import fbp  # noqa: E402
from physistruct.ct import make_angles  # noqa: E402
from physistruct.metrics import crack_metrics, eval_region  # noqa: E402
from physistruct.unet import UNet  # noqa: E402
from physistruct.utils import PROJECT_ROOT, ensure_dir, get_device, save_json, set_seed  # noqa: E402

VIEWS = [8, 16, 32]
DOSES = [1e3, 1e4, 1e5]


def fbp_window(V):
    """FBP filter window tuned on val for this view count (same as the FBP baseline)."""
    with open(PROJECT_ROOT / "configs/baselines_tuned.yaml") as f:
        t = yaml.safe_load(f)["fbp"]
    return t[min(t, key=lambda k: abs(int(k) - V))]["params"]["window"]


def noisy_fbp(sino, V, I0, angles, res, gen=None):
    """sino: (B, V, D) clean -> FBP of a Poisson-noisy measurement, (B, 1, res, res)."""
    if I0 is not None:
        counts = torch.poisson(I0 * torch.exp(-sino), generator=gen)
        sino = -torch.log(counts.clamp(min=1.0) / I0)
    return fbp(sino, angles[V], res, window=fbp_window(V)).clamp(-1, 3)[:, None]


def augment(tensors):
    k, flip = random.randint(0, 3), random.random() < 0.5
    out = []
    for t in tensors:
        t = torch.rot90(t, k, dims=(-2, -1))
        out.append(torch.flip(t, dims=(-1,)) if flip else t)
    return out


def soft_dice(logits, target, mask):
    p = torch.sigmoid(logits) * mask
    t = target * mask
    return 1 - (2 * (p * t).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="16")
    ap.add_argument("--I0", default="1e4")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tag", default="unet16")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    root = PROJECT_ROOT / "data/unet"
    mu = np.load(root / "mu.npy", mmap_mode="r")
    crack = np.load(root / "crack.npy", mmap_mode="r")
    obj = np.load(root / "object.npy", mmap_mode="r")
    sinos = {V: np.load(root / f"sino_{V}.npy", mmap_mode="r") for V in VIEWS}
    N, res = mu.shape[0], mu.shape[-1]
    train_idx, hold_idx = np.arange(0, N - 100), np.arange(N - 100, N)
    angles = {V: make_angles(V, device) for V in VIEWS}
    views = VIEWS if args.views == "mixed" else [int(args.views)]
    doses = DOSES if args.I0 == "mixed" else [None if args.I0 == "inf" else float(args.I0)]

    model = UNet().to(device)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    steps_per_epoch = len(train_idx) // args.batch
    total = args.epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.05)
    region_kernel = torch.ones(1, 1, 7, 7, device=device)

    # fixed holdout inputs (one noise draw per condition) for model selection
    hold = []
    g = torch.Generator(device=device).manual_seed(123)
    for V in views:
        for I0 in doses:
            s = torch.from_numpy(np.asarray(sinos[V][hold_idx])).to(device)
            hold.append((V, I0, torch.cat([noisy_fbp(s[i:i + 25], V, I0, angles, res, g)
                                           for i in range(0, len(hold_idx), 25)])))
    hold_crack = np.asarray(crack[hold_idx])
    hold_region = np.stack([eval_region(o, 3) for o in np.asarray(obj[hold_idx])])

    def holdout_score():
        model.eval()
        scores = []
        with torch.no_grad():
            for V, I0, x in hold:
                prob = torch.cat([torch.sigmoid(model(x[i:i + 25])[:, 1]) for i in range(0, len(x), 25)])
                prob = prob.cpu().numpy()
                scores += [crack_metrics(prob[j] > 0.5, hold_crack[j] & hold_region[j],
                                         hold_region[j], 1)["dice_tol"] for j in range(len(prob))]
        model.train()
        return float(np.mean(scores))

    out_dir = ensure_dir("results/unet")
    best, log, t0, step = -1.0, [], time.time(), 0
    for epoch in range(args.epochs):
        perm = np.random.permutation(train_idx)
        for b in range(steps_per_epoch):
            idx = np.sort(perm[b * args.batch:(b + 1) * args.batch])
            V, I0 = random.choice(views), random.choice(doses)
            s = torch.from_numpy(np.asarray(sinos[V][idx])).to(device)
            x = noisy_fbp(s, V, I0, angles, res)
            y_mu = torch.from_numpy(np.asarray(mu[idx]).astype(np.float32)).to(device)[:, None]
            y_cr = torch.from_numpy(np.asarray(crack[idx])).to(device).float()[:, None]
            m_ob = torch.from_numpy(np.asarray(obj[idx])).to(device).float()[:, None]
            x, y_mu, y_cr, m_ob = augment([x, y_mu, y_cr, m_ob])
            m_in = (F.conv2d(1 - m_ob, region_kernel, padding=3) == 0).float()   # eroded object
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            out = out.float()
            l_mu = (((out[:, :1] - y_mu).abs()) * m_ob).sum() / m_ob.sum()
            bce = F.binary_cross_entropy_with_logits(out[:, 1:], y_cr, reduction="none",
                                                     pos_weight=torch.tensor(10.0, device=device))
            l_cr = (bce * m_in).sum() / m_in.sum() + soft_dice(out[:, 1:], y_cr, m_in).mean()
            loss = l_mu + l_cr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        score = holdout_score()
        log.append({"epoch": epoch + 1, "loss": loss.item(), "l_mu": l_mu.item(), "l_crack": l_cr.item(),
                    "holdout_dice_tol": score, "time_min": round((time.time() - t0) / 60, 2)})
        flag = ""
        if score > best:
            best = score
            torch.save(model.state_dict(), out_dir / f"{args.tag}.pt")
            flag = "  (best, saved)"
        print(f"epoch {epoch + 1:3d}/{args.epochs}  loss {loss.item():.4f}  holdout Dice_tol {score:.3f}"
              f"  {(time.time() - t0) / 60:.1f} min{flag}", flush=True)
    save_json({"args": vars(args), "best_holdout_dice_tol": best, "log": log}, out_dir / f"{args.tag}.json")
    print(f"done. best holdout Dice_tol {best:.3f} -> results/unet/{args.tag}.pt")


if __name__ == "__main__":
    main()
