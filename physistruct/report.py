"""Automatic crack report: turn a crack map into measured cracks.

For every detected crack: length, mean width, orientation and position, in pixels and
in millimetres (field of view = 2 units = `field_of_view_mm`). Fragments closer than
`join_px` are treated as one crack, since thin cracks are often found as dashed lines.
The same function measures the ground-truth crack map, so the report can be checked.
"""

import base64

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

SQRT2 = float(np.sqrt(2.0))


def skeleton_length(sk):
    """Length (px) of a 1-px skeleton: 1 per straight step, sqrt(2) per diagonal step
    (diagonal steps that just cut the corner of an L-turn are not counted twice)."""
    sk = sk.astype(bool)
    h = sk[:, :-1] & sk[:, 1:]
    v = sk[:-1, :] & sk[1:, :]
    d1 = sk[:-1, :-1] & sk[1:, 1:]
    d2 = sk[:-1, 1:] & sk[1:, :-1]
    # a diagonal pair whose corner is also on the skeleton is already covered by two straight steps
    d1 = d1 & ~(sk[:-1, 1:] | sk[1:, :-1])
    d2 = d2 & ~(sk[:-1, :-1] | sk[1:, 1:])
    return float(h.sum() + v.sum() + SQRT2 * (d1.sum() + d2.sum()))


def crack_report(crack, field_of_view_mm=20.0, join_px=2, min_length_px=6.0):
    """Measure every crack in a boolean crack map (H, W) -> dict with a list of cracks and totals."""
    crack = np.asarray(crack, dtype=bool)
    n = crack.shape[0]
    mm = field_of_view_mm / n                                   # mm per pixel
    groups, k = ndimage.label(ndimage.binary_dilation(crack, iterations=join_px), structure=np.ones((3, 3)))
    cracks = []
    for g in range(1, k + 1):
        part = crack & (groups == g)
        if not part.any():
            continue
        sk = skeletonize(ndimage.binary_closing(part, iterations=join_px) | part)
        length = skeleton_length(sk)
        if length < min_length_px:
            continue
        ys, xs = np.nonzero(sk)
        pts = np.stack([xs, -ys], 1).astype(np.float64)        # image rows go down; y up for angles
        ang = 0.0
        if len(pts) > 2:
            c = pts - pts.mean(0)
            w, v = np.linalg.eigh(c.T @ c)
            ang = float(np.degrees(np.arctan2(v[1, -1], v[0, -1])) % 180.0)
        area = float(part.sum())
        cracks.append({
            "length_px": round(length, 1), "length_mm": round(length * mm, 2),
            "width_px": round(area / max(length, 1.0), 2), "width_mm": round(area / max(length, 1.0) * mm, 3),
            "angle_deg": round(ang, 0),
            "x_mm": round((float(xs.mean()) + 0.5) * mm - field_of_view_mm / 2, 2),
            "y_mm": round(field_of_view_mm / 2 - (float(ys.mean()) + 0.5) * mm, 2),
        })
    cracks.sort(key=lambda c: -c["length_px"])
    for i, c in enumerate(cracks):
        c["id"] = i + 1
    return {
        "n_cracks": len(cracks),
        "total_length_mm": round(sum(c["length_mm"] for c in cracks), 2),
        "longest_mm": cracks[0]["length_mm"] if cracks else 0.0,
        "max_width_mm": max((c["width_mm"] for c in cracks), default=0.0),
        "mm_per_px": round(mm, 4),
        "cracks": cracks,
    }


# ------------------------------------------------------------------ inspection report image
_STOPS = [(0.0, (2, 3, 10)), (0.3, (8, 16, 34)), (0.55, (38, 58, 90)), (0.66, (80, 112, 152)),
          (0.85, (175, 208, 236)), (1.0, (250, 255, 255))]


def _ice_lut():
    lut = np.zeros((256, 3), np.uint8)
    for i in range(256):
        t = i / 255
        k = 0
        while k < len(_STOPS) - 2 and t > _STOPS[k + 1][0]:
            k += 1
        (t0, c0), (t1, c1) = _STOPS[k], _STOPS[k + 1]
        w = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
        lut[i] = [c0[c] + (c1[c] - c0[c]) * w for c in range(3)]
    return lut


def _font(size, bold=False):
    from PIL import ImageFont
    for name in (("arialbd.ttf", "segoeuib.ttf") if bold else ("arial.ttf", "segoeui.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_inspection_png(record, path, tile=300):
    """One-page inspection report of a saved scan: the true specimen and every method's
    reconstruction with its detected cracks, scores and physics check, plus the crack report."""
    from PIL import Image, ImageDraw, ImageFilter
    lut = _ice_lut()
    panels = [("Ground truth", record["gt"])] + [(r["label"], r) for r in record["results"]]
    pad, head = 28, 112
    n_rows = max([len((r.get("report") or {}).get("cracks", [])[:6]) for r in [record["gt"]] + record["results"]] + [1])
    foot = 120 + 26 * n_rows
    W = pad + len(panels) * (tile + pad)
    img = Image.new("RGB", (W, head + tile + 70 + foot), (11, 20, 38))
    d = ImageDraw.Draw(img)
    d.text((pad, 24), "PhysiStruct AI · inspection report", fill=(232, 243, 255), font=_font(30, True))
    d.text((pad, 66), f"{record['time']}  ·  {record['views']} X-ray views  ·  dose {record['dose']}  ·  "
           f"material: {record['material']}  ·  crack detector: {record['detector']}", fill=(140, 165, 200), font=_font(18))
    for i, (name, r) in enumerate(panels):
        x = pad + i * (tile + pad)
        n = r["size"]
        mu = np.frombuffer(base64.b64decode(r["mu"]), np.uint8).reshape(n, n)
        crack = np.frombuffer(base64.b64decode(r["crack"]), np.uint8).reshape(n, n) > 0
        base = Image.fromarray(lut[mu]).resize((tile, tile), Image.BICUBIC)
        mask = Image.fromarray((crack * 255).astype(np.uint8)).resize((tile, tile), Image.NEAREST)
        orange = Image.new("RGB", (tile, tile), (255, 122, 69))
        base = Image.composite(orange, base, mask.filter(ImageFilter.GaussianBlur(3)).point(lambda v: min(255, v * 2)))
        img.paste(Image.composite(orange, base, mask), (x, head))
        ours = name.startswith("PhysiStruct")
        d.text((x, head + tile + 10), name, fill=(46, 242, 255) if ours else (232, 243, 255), font=_font(20, True))
        if "dice" in r:
            c2 = r.get("chi2")
            d.text((x, head + tile + 38), f"Dice {r['dice']:.2f}" + (f"   χ² {c2:.2f}" if c2 is not None else ""),
                   fill=(167, 188, 214), font=_font(17))
    # crack report table: PhysiStruct vs ground truth
    y = head + tile + 84
    d.line([(pad, y - 12), (W - pad, y - 12)], fill=(30, 51, 82), width=2)
    ours = next((r for r in record["results"] if r["label"].startswith("PhysiStruct")), None)
    for col, (title, rep) in enumerate([("Crack report · PhysiStruct", ours and ours.get("report")),
                                        ("Ground truth", record["gt"].get("report"))]):
        x = pad + col * (W // 2)
        d.text((x, y), title, fill=(232, 243, 255), font=_font(20, True))
        if not rep:
            continue
        d.text((x, y + 32), f"{rep['n_cracks']} crack{'' if rep['n_cracks'] == 1 else 's'} · total length {rep['total_length_mm']:.1f} mm · "
               f"longest {rep['longest_mm']:.1f} mm · max width {rep['max_width_mm']:.2f} mm",
               fill=(167, 188, 214), font=_font(17))
        d.text((x, y + 64), "#     length      width       angle     position (x, y)", fill=(110, 134, 166), font=_font(15))
        for j, c in enumerate(rep["cracks"][:6]):
            d.text((x, y + 90 + j * 26), f"{c['id']:<5} {c['length_mm']:>5.1f} mm   {c['width_mm']:.2f} mm   "
                   f"{c['angle_deg']:>4.0f}°      ({c['x_mm']:+.1f}, {c['y_mm']:+.1f}) mm",
                   fill=(232, 243, 255), font=_font(16))
    img.save(path)
    return path
