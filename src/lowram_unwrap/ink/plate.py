"""Image outputs: 1:1 PNGs and a comparison plate (CT fibres | forward ink | reverse control) with a 1 cm scale bar."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _u8(a, valid):
    return (np.where(valid, np.clip(a, 0, 1), 0) * 255).astype(np.uint8)


def fibers_u8(f, valid):
    lo, hi = np.percentile(f[valid], [1, 99]) if valid.any() else (0, 255)
    return _u8((f - lo) / max(hi - lo, 1e-6), valid)


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def scale_bar(img: Image.Image, voxel_um: float, y: int, x0: int = 16, color=255):
    """Draws a 1 cm bar with its label at height y (pixels at 1 voxel / pixel)."""
    d = ImageDraw.Draw(img)
    L = int(round(10000.0 / voxel_um))
    w = 5
    d.rectangle([x0, y - w, x0 + L, y + w], fill=color)
    d.text((x0, y - w - 30), "1 cm", fill=color, font=_font(24))
    return img


def save_maps(out, fibers, ff, fr, valid, voxel_um, reader, title=""):
    imgs = {"fibers": fibers_u8(fibers, valid), f"{reader}_fwd": _u8(ff, valid), f"{reader}_rev": _u8(fr, valid)}
    for k, a in imgs.items():
        Image.fromarray(a).save(os.path.join(out, f"{k}.png"))
    H, W = ff.shape
    L = int(round(10000.0 / voxel_um))
    side = W <= 1.5 * H                        # panels side by side, else stacked
    gap, head, foot = 24, 56, 70
    if side:
        cw, ch = max(3 * W + 2 * gap, L + 40), H + head + foot
        pos = [(head, i * (W + gap)) for i in range(3)]
    else:
        cw, ch = max(W, L + 40), 3 * (H + head) + 2 * gap + foot
        pos = [(head + i * (H + head + gap), 0) for i in range(3)]
    plate = np.zeros((ch, cw), np.uint8)
    for (r, c), a in zip(pos, imgs.values()):
        plate[r:r + H, c:c + W] = a
    im = Image.fromarray(plate)
    d = ImageDraw.Draw(im)
    labels = ["CT fibres (surface layer)", f"{reader.upper()} forward", f"{reader.upper()} reverse (forward scale)"]
    for (r, c), lab in zip(pos, labels):
        d.text((c + 8, r - head + 14), lab, fill=255, font=_font(26))
    if title:
        d.text((max(8, cw - 16 * len(title) - 8), ch - foot + 20), title, fill=180, font=_font(24))
    scale_bar(im, voxel_um, ch - 18)
    im.save(os.path.join(out, "plate.png"))
    return os.path.join(out, "plate.png")
