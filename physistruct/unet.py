"""Supervised baseline: U-Net post-processing of FBP (FBPConvNet, Jin et al. 2017).

Input:  FBP reconstruction of a sparse, noisy sinogram (1 x H x W).
Output: 2 channels, (0) attenuation mu, (1) crack logit.

Unlike PhysiStruct, this model needs a large labelled training set and is
trained for one acquisition setting; it has no measurement-consistency step.
"""

from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from .utils import PROJECT_ROOT


def fbp_window(V):
    """FBP filter window tuned on val for this view count (as for the FBP baseline)."""
    t = yaml.safe_load((PROJECT_ROOT / "configs/baselines_tuned.yaml").read_text(encoding="utf-8"))["fbp"]
    return t[min(t, key=lambda k: abs(int(k) - V))]["params"]["window"]


@lru_cache(maxsize=4)
def load_unet(tag, device_str):
    model = UNet().to(device_str)
    model.load_state_dict(torch.load(PROJECT_ROOT / f"results/unet/{tag}.pt", map_location=device_str))
    model.eval()
    return model


@torch.no_grad()
def unet_predict(p, angles, res, tag="unet_mixed"):
    """U-Net estimate (mu, crack probability) from a measured sinogram (V, D)."""
    from .baselines import fbp
    model = load_unet(tag, str(p.device))
    x = fbp(p, angles, res, window=fbp_window(len(angles))).clamp(-1, 3)[None, None]
    out = model(x)[0]
    return out[0], torch.sigmoid(out[1])


def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=2, base=32, depth=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([_block(in_ch, chs[0])] +
                                  [_block(chs[i], chs[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2)
                                 for i in reversed(range(depth))])
        self.dec = nn.ModuleList([_block(2 * chs[i], chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, inp):
        x, skips = inp, []
        for i, blk in enumerate(self.down):
            x = blk(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        out = self.head(x)
        # residual learning (as in FBPConvNet): mu = FBP input + learned correction
        mu = inp[:, :1] + out[:, :1]
        return torch.cat([mu, out[:, 1:]], dim=1)
