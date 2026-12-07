"""Surface volume from a tifxyz: smoothed positions, normals oriented towards the scroll centre line, and a 31-layer
trilinear level-0 export (k = -15..+15 voxels along the normal) that only touches the chunks the surface crosses."""
from __future__ import annotations

import logging
import time

import numpy as np
from scipy import ndimage as ndi

LOG = logging.getLogger(__name__)
K_OFFSETS = np.arange(-15, 16, dtype=np.int32)


def positions_and_normals(X, Y, Z, valid, umb):
    """Gaussian-smoothed positions (sigma 2 px) and unit normals pointing towards the centre line (recto side of a
    Herculaneum sheet faces the scroll centre). Invalid grid points are filled with their nearest valid neighbour
    before smoothing so that borders are not pulled towards (-1, -1, -1)."""
    P = np.stack([X, Y, Z], axis=-1).astype(np.float64)
    if not valid.all():
        idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        P = P[idx[0], idx[1]]
    P_sm = np.stack([ndi.gaussian_filter(P[..., c], 2.0, mode="nearest") for c in range(3)], axis=-1)
    gu = np.gradient(P_sm, axis=1)
    gv = np.gradient(P_sm, axis=0)
    N = np.cross(gu, gv)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    uz, ux, uy = umb
    cx_u = np.interp(P_sm[..., 2], uz, ux)
    cy_u = np.interp(P_sm[..., 2], uz, uy)
    dot = N[..., 0] * (P_sm[..., 0] - cx_u) + N[..., 1] * (P_sm[..., 1] - cy_u)
    sign = 1.0 if float(np.median(dot[valid])) < 0 else -1.0
    return P_sm.astype(np.float32), (N * sign).astype(np.float32), sign


def export_surface_volume(vol0, P32, N32, delta_k=None, valid=None):
    """uint8 (31, H, W): CT sampled trilinearly at P + (k + delta_k) N, k = -15..+15. Level-0 chunks are streamed
    (disk cache if configured), one z-slab of chunks at a time."""
    t0 = time.time()
    C0 = vol0.chunks[0]
    assert vol0.chunks == (C0, C0, C0), "cubic level-0 chunks expected"
    H, W = P32.shape[:2]
    P_base = P32 if delta_k is None else (P32 + delta_k[..., None] * N32)
    margin = 16 if delta_k is None else 24
    needed = set()
    for kk in (int(K_OFFSETS[0]), 0, int(K_OFFSETS[-1])):
        q = P_base + float(kk) * N32
        if valid is not None:
            q = q[valid]
        z0 = np.floor(q[..., 2]).astype(np.int64); y0 = np.floor(q[..., 1]).astype(np.int64); x0 = np.floor(q[..., 0]).astype(np.int64)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    keys = np.unique(((z0 + dz) // C0 << 32) | (((y0 + dy) // C0 & 0xFFFF) << 16) | ((x0 + dx) // C0 & 0xFFFF))
                    for k64 in keys:
                        needed.add((int(k64 >> 32), int((k64 >> 16) & 0xFFFF), int(k64 & 0xFFFF)))
    needed = {k for k in needed if min(k) >= 0}
    vol0.prefetch(needed)
    z_all = P_base[..., 2] if valid is None else np.where(valid, P_base[..., 2], np.nan)
    cz_min = int(np.floor(np.nanmin(z_all) - margin)) // C0
    cz_max = int(np.floor(np.nanmax(z_all) + margin)) // C0
    zmax_r = np.nanmax(z_all, axis=1); zmin_r = np.nanmin(z_all, axis=1)
    sv = np.zeros((len(K_OFFSETS), H, W), dtype=np.uint8)
    for cz in range(cz_min, cz_max + 1):
        z_lo_c, z_hi_c = cz * C0 - margin, (cz + 1) * C0 + margin
        rows_cz = np.where((zmax_r >= z_lo_c) & (zmin_r <= z_hi_c))[0]
        if len(rows_cz) == 0:
            continue
        r0_c, r1_c = int(rows_cz[0]), int(rows_cz[-1]) + 1
        P_sub, N_sub = P_base[r0_c:r1_c], N32[r0_c:r1_c]
        cys = sorted({cy for (czk, cy, cx) in needed if czk in (cz, cz + 1)})
        cxs = sorted({cx for (czk, cy, cx) in needed if czk in (cz, cz + 1)})
        if not cys or not cxs:
            continue
        cy0, cy1, cx0, cx1 = min(cys), max(cys), min(cxs), max(cxs)
        has_next = any(czk == cz + 1 for (czk, _, _) in needed)
        nz_slab = C0 + (1 if has_next else 0)
        ny_slab, nx_slab = (cy1 - cy0 + 1) * C0, (cx1 - cx0 + 1) * C0
        slab = np.zeros((nz_slab, ny_slab, nx_slab), dtype=np.uint8)
        for cy in range(cy0, cy1 + 1):
            for cx in range(cx0, cx1 + 1):
                if (cz, cy, cx) in needed:
                    slab[:C0, (cy - cy0) * C0:(cy - cy0 + 1) * C0, (cx - cx0) * C0:(cx - cx0 + 1) * C0] = vol0.fetch((cz, cy, cx))
                if has_next and (cz + 1, cy, cx) in needed:
                    slab[C0, (cy - cy0) * C0:(cy - cy0 + 1) * C0, (cx - cx0) * C0:(cx - cx0 + 1) * C0] = vol0.fetch((cz + 1, cy, cx))[0]
        z_base, y_base, x_base = cz * C0, cy0 * C0, cx0 * C0
        for ki, kk in enumerate(K_OFFSETS):
            q = P_sub + float(kk) * N_sub
            zf, yf, xf = q[..., 2] - z_base, q[..., 1] - y_base, q[..., 0] - x_base
            m = (zf >= 0.0) & (zf < C0) & (yf >= 0.0) & (yf < ny_slab - 1) & (xf >= 0.0) & (xf < nx_slab - 1)
            if not np.any(m):
                continue
            zi = np.floor(zf[m]).astype(np.int32); yi = np.floor(yf[m]).astype(np.int32); xi = np.floor(xf[m]).astype(np.int32)
            dz = (zf[m] - zi).astype(np.float32); dy = (yf[m] - yi).astype(np.float32); dx = (xf[m] - xi).astype(np.float32)
            zi1 = np.minimum(zi + 1, nz_slab - 1)
            c00 = slab[zi, yi, xi].astype(np.float32) * (1.0 - dx) + slab[zi, yi, xi + 1].astype(np.float32) * dx
            c01 = slab[zi, yi + 1, xi].astype(np.float32) * (1.0 - dx) + slab[zi, yi + 1, xi + 1].astype(np.float32) * dx
            c10 = slab[zi1, yi, xi].astype(np.float32) * (1.0 - dx) + slab[zi1, yi, xi + 1].astype(np.float32) * dx
            c11 = slab[zi1, yi + 1, xi].astype(np.float32) * (1.0 - dx) + slab[zi1, yi + 1, xi + 1].astype(np.float32) * dx
            val = (c00 * (1.0 - dy) + c01 * dy) * (1.0 - dz) + (c10 * (1.0 - dy) + c11 * dy) * dz
            sv_slice = sv[ki, r0_c:r1_c]
            sv_slice[m] = np.clip(np.rint(val), 0, 255).astype(np.uint8)
        del slab
    if valid is not None:
        sv[:, ~valid] = 0
    LOG.info(f"surface volume {sv.shape}: {len(needed)} level-0 chunks, {time.time() - t0:.1f} s")
    return sv, len(needed)
