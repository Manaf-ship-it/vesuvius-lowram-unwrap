"""Scroll centre line (umbilicus): official JSON (control points {x, y, z}), or estimated from the CT alone -
by convergence of the sheet normals of level-2 slices (default) or by the barycentre of the coarse CT mask."""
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


# ---------------------------------------------------------------------------------------------------------------------
# Centre line from the CT alone: convergence of the sheet normals (structure tensor) on a few level-2 slices
# ---------------------------------------------------------------------------------------------------------------------
def otsu_threshold(values, nbins=256):
    """Otsu threshold of a 1-D sample (numpy only)."""
    v = np.asarray(values, np.float64).ravel()
    hist, edges = np.histogram(v, bins=nbins)
    mids = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist).astype(np.float64); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1); m1 = ((hist * mids).sum() - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    return float(mids[int(np.argmax(w0 * w1 * (m0 - m1) ** 2))])


def structure_tensor_normals(img, sigma_grad=1.0, sigma_int=4.0):
    """In-plane sheet normal = dominant eigenvector of the 2-D structure tensor (gradient direction across sheets).
    Returns nx, ny, coherence in [0, 1]."""
    from scipy import ndimage as ndi
    f = img.astype(np.float32)
    gy, gx = ndi.gaussian_filter(f, sigma_grad, order=(1, 0)), ndi.gaussian_filter(f, sigma_grad, order=(0, 1))
    jxx, jyy, jxy = (ndi.gaussian_filter(a, sigma_int) for a in (gx * gx, gy * gy, gx * gy))
    tr = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(tr, 1e-6)
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    return np.cos(th).astype(np.float32), np.sin(th).astype(np.float32), coh.astype(np.float32)


def papyrus_mask(img):
    """Papyrus pixels of a slice (Otsu on the non-zero CT, largest connected component) and its filled envelope."""
    from scipy import ndimage as ndi
    nz = img[img > 0]
    th = otsu_threshold(nz[::7]) if nz.size > 100 else 50.0
    m = ndi.gaussian_filter(img.astype(np.float32), 0.7) > th
    lb, n = ndi.label(m)
    if n:
        m &= lb == (np.argmax(np.bincount(lb.ravel())[1:]) + 1)
    yy, xx = np.mgrid[-5:6, -5:6]
    env = ndi.binary_fill_holes(ndi.binary_closing(m, structure=yy ** 2 + xx ** 2 <= 25))
    return m, env, th


def center_from_normals(img, coh_min=0.25, step=4, n_iter=3):
    """Winding centre of a slice: weighted least-squares point closest to all sheet-normal lines (weights = coherence),
    with 3 rounds of rejection of lines farther than 2x the median distance. Returns ((cy, cx) in slice pixels, info)."""
    nx, ny, coh = structure_tensor_normals(img)
    m, env, _ = papyrus_mask(img)
    yy, xx = np.nonzero(m & (coh >= coh_min))
    keep = (yy % step == 0) & (xx % step == 0)
    yy, xx = yy[keep], xx[keep]
    if len(yy) < 50:
        raise RuntimeError("too few coherent papyrus pixels to locate the winding centre")
    n = np.stack([nx[yy, xx], ny[yy, xx]], 1).astype(np.float64)
    p = np.stack([xx, yy], 1).astype(np.float64)
    w = coh[yy, xx].astype(np.float64)
    use = np.ones(len(p), bool)
    for _ in range(n_iter + 1):
        proj = np.eye(2)[None] - n[use][:, :, None] * n[use][:, None, :]
        A = (w[use][:, None, None] * proj).sum(0)
        b = (w[use][:, None, None] * proj @ p[use][:, :, None]).sum(0)[:, 0]
        c = np.linalg.solve(A, b)
        d = p - c
        dist = np.abs(d[:, 0] * (-n[:, 1]) + d[:, 1] * n[:, 0])
        use = dist <= 2.0 * np.median(dist[use])
    hy, hx = np.nonzero(env)
    r95 = float(np.percentile(np.hypot(hx - c[0], hy - c[1]), 95)) if len(hy) else float("nan")
    return (float(c[1]), float(c[0])), {"n_lines": int(use.sum()), "median_line_distance_px": round(float(np.median(dist[use])), 2),
                                        "rmax_p95_px": round(r95, 1)}


def estimate_from_normals(volume_url: str, z_range, n_planes: int = 5, level: int = 2):
    """Centre line from the CT alone: winding centre of `n_planes` level-`level` slices spread over `z_range`
    (level-0 voxels). Returns control points in level-0 voxels (fit them with degree <= 1 in z)."""
    arr = None
    for lv in (level, level + 1, level - 1):
        try:
            arr = open_level(volume_url, lv, max_mem_chunks=0, threads=24)
            level = lv
            break
        except FileNotFoundError:
            continue
    if arr is None:
        raise FileNotFoundError(f"no level {level} in {volume_url}")
    f = 2 ** level
    cps, info = [], []
    for z in np.linspace(z_range[0], z_range[1], n_planes):
        zl = int(np.clip(round(z / f), 0, arr.shape[0] - 1))
        try:
            (cy, cx), d = center_from_normals(arr.read_plane(zl))
        except RuntimeError as e:
            LOG.info(f"centre at z={zl * f}: {e}")
            continue
        cps.append({"z": float(zl * f), "x": cx * f, "y": cy * f})
        info.append({"z": float(zl * f), **d})
    if len(cps) < 2:
        raise RuntimeError("could not estimate the winding centre from the CT slices")
    LOG.info(f"centre line estimated from sheet normals on {len(cps)} level-{level} slices: "
             + ", ".join(f"z={p['z']:.0f} ({p['x']:.0f}, {p['y']:.0f})" for p in cps))
    return {"control_points": cps, "planes": info, "source": f"convergence of sheet normals, {len(cps)} level-{level} slices, degree-1 fit"}


def centre_line(umbilicus, volume_url, z_lo, z_hi, mode="normals"):
    """(z, x, y) sampled centre line for a z range: official JSON if given, else estimated from the CT
    (`mode` = "normals": convergence of sheet normals, fitted with degree <= 1; "mask": coarse mask barycentre)."""
    if umbilicus:
        uz, ux, uy = load_control_points(umbilicus)
        return smooth_polynomial(uz, ux, uy, z_lo, z_hi), umbilicus
    if mode == "normals":
        try:
            est = estimate_from_normals(volume_url, (z_lo, z_hi))
            deg = 1
        except RuntimeError as e:
            LOG.info(f"normal convergence failed ({e}); falling back to the CT mask barycentre")
            est, deg = estimate_from_mask(volume_url, z_range=(z_lo, z_hi)), 4
    elif mode == "mask":
        est, deg = estimate_from_mask(volume_url, z_range=(z_lo, z_hi)), 4
    else:
        raise ValueError(f"unknown umbilicus mode {mode!r}")
    cps = est["control_points"]
    uz, ux, uy = (np.array([p[k] for p in cps], np.float64) for k in ("z", "x", "y"))
    return smooth_polynomial(uz, ux, uy, z_lo, z_hi, deg=deg), est["source"]
