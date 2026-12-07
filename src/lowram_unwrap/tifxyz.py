"""Read / write VC3D `tifxyz` quad-mesh surfaces (x.tif, y.tif, z.tif float32 + meta.json; invalid points = -1)."""
from __future__ import annotations

import json
import os
import uuid as _uuid

import numpy as np
import tifffile
from scipy import ndimage as ndi

from .zarr_http import http_get, s3_to_https


def fetch_tifxyz(src: str, dst_dir: str) -> str:
    """Copy a remote (http/s3) tifxyz folder to `dst_dir`; local paths are returned unchanged."""
    if not src.startswith(("http://", "https://", "s3://")):
        return src
    url = s3_to_https(src).rstrip("/")
    os.makedirs(dst_dir, exist_ok=True)
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        p = os.path.join(dst_dir, name)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            continue
        st, data = http_get(f"{url}/{name}")
        if st != 200:
            raise FileNotFoundError(f"{url}/{name}")
        with open(p, "wb") as f:
            f.write(data)
    return dst_dir


def read_tifxyz(d: str):
    """Returns (X, Y, Z, valid, meta). Coordinates in level-0 voxels, grid spacing 1/scale voxels."""
    X = tifffile.imread(os.path.join(d, "x.tif")).astype(np.float32)
    Y = tifffile.imread(os.path.join(d, "y.tif")).astype(np.float32)
    Z = tifffile.imread(os.path.join(d, "z.tif")).astype(np.float32)
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    valid = (X > 0) & (Y > 0) & (Z > 0) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
    return X, Y, Z, valid, meta


def read_mask(d: str, name: str = "mask_valid.tif"):
    """Optional analysis mask stored next to a dense (scale 1) tifxyz; None if absent."""
    p = os.path.join(d, name)
    return tifffile.imread(p) > 0 if os.path.exists(p) else None


def densify(X, Y, Z, valid, scale):
    """Bilinear upsampling of a coarse tifxyz grid to ~1 voxel per pixel (as when rendering a VC3D segment).
    Only cells whose 4 corners are valid are interpolated. Returns float32 arrays and the dense validity mask."""
    s = float(scale[0]) if np.ndim(scale) else float(scale)
    f = 1.0 / s if s > 0 else 1.0
    if abs(f - 1.0) < 1e-6:
        return X, Y, Z, valid
    H, W = X.shape
    Hd, Wd = int(round((H - 1) * f)) + 1, int(round((W - 1) * f)) + 1
    r = np.linspace(0, H - 1, Hd, dtype=np.float32)
    c = np.linspace(0, W - 1, Wd, dtype=np.float32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    out = [ndi.map_coordinates(np.where(valid, A, 0).astype(np.float32), [rr, cc], order=1, mode="nearest") for A in (X, Y, Z)]
    r0 = np.clip(np.floor(rr).astype(np.int32), 0, H - 1); c0 = np.clip(np.floor(cc).astype(np.int32), 0, W - 1)
    r1 = np.minimum(r0 + 1, H - 1); c1 = np.minimum(c0 + 1, W - 1)
    vd = valid[r0, c0] & valid[r0, c1] & valid[r1, c0] & valid[r1, c1]
    return out[0], out[1], out[2], vd


def write_tifxyz(d: str, X, Y, Z, valid, step: int = 1, extra_meta: dict | None = None):
    """Writes a VC3D-compatible tifxyz. `step` > 1 subsamples the dense (1 vox/px) grid (scale = 1/step)."""
    os.makedirs(d, exist_ok=True)
    Xs, Ys, Zs, vs = (A[::step, ::step] for A in (X, Y, Z, valid))
    out = []
    for A in (Xs, Ys, Zs):
        B = np.where(vs, A, -1.0).astype(np.float32)
        out.append(B)
    for name, B in zip(("x", "y", "z"), out):
        tifffile.imwrite(os.path.join(d, f"{name}.tif"), B)
    pts = np.stack([Xs[vs], Ys[vs], Zs[vs]], axis=1) if vs.any() else np.zeros((1, 3), np.float32)
    meta = {"bbox": [pts.min(0).tolist(), pts.max(0).tolist()], "format": "tifxyz", "scale": [1.0 / step, 1.0 / step],
            "type": "seg", "uuid": os.path.basename(os.path.normpath(d)) or str(_uuid.uuid4())}
    if extra_meta:
        meta.update(extra_meta)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta
