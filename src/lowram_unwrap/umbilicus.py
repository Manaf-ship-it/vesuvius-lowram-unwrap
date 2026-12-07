"""Scroll centre line (umbilicus): official JSON (control points {x, y, z}) or a coarse estimate from the CT mask."""
from __future__ import annotations

import json
import logging

import numpy as np

from .zarr_http import open_level, read_text

LOG = logging.getLogger(__name__)


def load_control_points(src: str):
    d = json.loads(read_text(src))
    cps = d["control_points"] if isinstance(d, dict) else d
    cps = sorted(cps, key=lambda p: p["z"])
    return (np.array([p["z"] for p in cps], np.float64), np.array([p["x"] for p in cps], np.float64),
            np.array([p["y"] for p in cps], np.float64))


def smooth_polynomial(uz, ux, uy, z_lo, z_hi, deg=4, n=1001, margin=600.0):
    """Degree-`deg` least-squares fit of x(z), y(z) on control points within [z_lo - margin, z_hi + margin],
    sampled on n points (same smoothing as the validated pipeline)."""
    m = (uz >= z_lo - margin) & (uz <= z_hi + margin)
    if m.sum() < deg + 2:
        m = np.argsort(np.abs(uz - 0.5 * (z_lo + z_hi)))[:max(deg + 2, 6)]
    zz = np.linspace(z_lo - margin, z_hi + margin, n)
    deg = int(min(deg, max(0, np.count_nonzero(m) if m.dtype == bool else len(m)) - 1))
    return zz, np.polyval(np.polyfit(uz[m], ux[m], deg), zz), np.polyval(np.polyfit(uz[m], uy[m], deg), zz)


def estimate_from_mask(volume_url: str, level: int = 5, n_heights: int = 7, thr: int = 40, z_range=None):
    """Barycentre of the CT foreground on a coarse level at a few heights (no annotation needed).
    Returns control points in level-0 voxels and a robust outer radius (p95)."""
    for lv in range(level, -1, -1):   # coarsest available level
        try:
            arr = open_level(volume_url, lv, max_mem_chunks=0)
            level = lv
            break
        except FileNotFoundError:
            continue
    f = 2 ** level
    Z = arr.shape[0]
    lo, hi = (0.2, 0.8) if z_range is None else (max(0.0, z_range[0] / (Z * f)), min(1.0, z_range[1] / (Z * f)))
    cps, rmax = [], []
    for fz in np.linspace(lo, hi, n_heights):
        z = int(fz * (Z - 1))
        sl = arr.read(z, z + 1, 0, arr.shape[1], 0, arr.shape[2])[0]
        yy, xx = np.nonzero(sl > thr)
        if len(yy) < 100:
            continue
        cy, cx = float(yy.mean()) * f, float(xx.mean()) * f
        cps.append({"z": float(z * f), "x": cx, "y": cy})
        rmax.append(float(np.percentile(np.hypot(xx * f - cx, yy * f - cy), 95)))
    if not cps:
        raise RuntimeError("could not estimate the scroll centre line (empty CT mask)")
    LOG.info(f"umbilicus estimated from the level-{level} CT mask at {len(cps)} heights")
    return {"control_points": cps, "rmax_p95": float(np.median(rmax)), "source": f"CT mask barycentre, level {level}"}
