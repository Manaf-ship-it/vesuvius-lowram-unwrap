"""Window planning on the coarse CT (and the lasagna field when available), and HercuViT v0 sheet inference (one .asv mesh database per row).

A window is a 128^3 level-0 cube on a 64-voxel grid (overlap 0.5). A row is the set of windows with the same z origin."""
from __future__ import annotations

import logging
import os
import time

import numpy as np

from ..zarr_http import ZarrArray

LOG = logging.getLogger(__name__)
P, STEP = 128, 64
AIR_MAX = 25            # windows whose CT maximum is below this value are skipped (air)
MODEL_HF = "jimmylomro/hercuvit-v0"


def _window_means(slab32, ny, nx):
    """Mean of every 128^3 window (= 32^3 at level 2, step 16 at level 2) of a 32-slice level-2 slab."""
    s = slab32.astype(np.float64).sum(axis=0)
    n_y, n_x = ny + 1, nx + 1
    pad = np.zeros((n_y * 16, n_x * 16))
    h, w = min(s.shape[0], n_y * 16), min(s.shape[1], n_x * 16)
    pad[:h, :w] = s[:h, :w]
    cell = pad.reshape(n_y, 16, n_x, 16).sum(axis=(1, 3))
    win = cell[:-1, :-1] + cell[1:, :-1] + cell[:-1, 1:] + cell[1:, 1:]
    return win / float(32 ** 3)


def plan_windows(ct_l2: ZarrArray, gm_l2: ZarrArray | None, z_min: int, z_max: int, umb, theta_deg, r_range, ct_min=50.0,
                 gm_min=0.045, gm_scale=1000.0, xy_box=None, env_min=0.5):
    """Windows inside the box: rows oz in [z_min, z_max - 128] (step 64), window centre within the angular sector
    `theta_deg` = (lo, hi) (degrees, atan2(y - y_c, x - x_c) around the centre line) and radius range `r_range`
    (level-0 voxels), and - if `xy_box` = (x_min, x_max, y_min, y_max) is given - window entirely inside that box.
    Kept if the level-2 CT mean >= ct_min and, with lasagna (`gm_l2`), the lasagna gradient magnitude mean >= gm_min;
    without lasagna, if >= `env_min` of the window lies inside the papyrus envelope of the level-2 slices (CT only)."""
    uz, ux, uy = umb
    oz0 = int(np.ceil(z_min / STEP)) * STEP
    rows_oz = list(range(oz0, z_max - P + 1, STEP))
    if not rows_oz:
        raise ValueError("z range shorter than one 128-voxel window")
    xc_all = np.interp(np.array(rows_oz) + P / 2, uz, ux); yc_all = np.interp(np.array(rows_oz) + P / 2, uz, uy)
    if xy_box is not None:
        bx0, bx1, by0, by1 = (int(v) for v in xy_box)
        y_lo, y_hi = max(0, by0 // STEP * STEP), min(ct_l2.shape[1] * 4, by1)
        x_lo, x_hi = max(0, bx0 // STEP * STEP), min(ct_l2.shape[2] * 4, bx1)
    else:
        rmax = r_range[1] + P
        y_lo = int(max(0, (min(yc_all) - rmax) // STEP * STEP)); y_hi = int(min(ct_l2.shape[1] * 4, max(yc_all) + rmax + P))
        x_lo = int(max(0, (min(xc_all) - rmax) // STEP * STEP)); x_hi = int(min(ct_l2.shape[2] * 4, max(xc_all) + rmax + P))
    z2a, z2b = rows_oz[0] // 4, rows_oz[-1] // 4 + 32
    ct = ct_l2.read(z2a, z2b, y_lo // 4, -(-y_hi // 4), x_lo // 4, -(-x_hi // 4))
    if gm_l2 is not None:
        gm = gm_l2.read(z2a, z2b, y_lo // 4, -(-y_hi // 4), x_lo // 4, -(-x_hi // 4))
    else:                     # CT only: papyrus envelope of every level-2 slice of the box
        from ..umbilicus import papyrus_mask
        env = np.zeros(ct.shape, np.uint8)
        for i in range(ct.shape[0]):
            if ct[i].any():
                env[i] = papyrus_mask(ct[i])[1]
    ny, nx = (y_hi - y_lo - P) // STEP + 1, (x_hi - x_lo - P) // STEP + 1
    t_lo, t_hi = theta_deg
    rows, stats = {}, {}
    for oz, xc, yc in zip(rows_oz, xc_all, yc_all):
        i = oz // 4 - z2a
        ct_m = _window_means(ct[i:i + 32], ny, nx)
        if gm_l2 is not None:
            ok = (_window_means(gm[i:i + 32], ny, nx) / gm_scale) >= gm_min
        else:
            ok = _window_means(env[i:i + 32], ny, nx) >= env_min
        iy, ix = np.mgrid[0:ny, 0:nx]
        oy, ox = y_lo + iy * STEP, x_lo + ix * STEP
        cy, cx = oy + P / 2, ox + P / 2
        r = np.hypot(cx - xc, cy - yc)
        th = np.degrees(np.arctan2(cy - yc, cx - xc))
        in_sec = ((th - t_lo) % 360.0) <= ((t_hi - t_lo) % 360.0 or 360.0)
        sel = (ct_m >= ct_min) & ok & in_sec & (r >= r_range[0]) & (r <= r_range[1])
        if xy_box is not None:
            sel &= (ox >= bx0) & (ox + P <= bx1) & (oy >= by0) & (oy + P <= by1)
        rows[oz] = [[int(y_lo + a * STEP), int(x_lo + b * STEP)] for a, b in np.argwhere(sel)]
        stats[oz] = int(sel.sum())
    crit = {"ct_l2_mean_min": ct_min, "window": P, "step": STEP, "theta_deg": list(theta_deg), "r_range_vox": list(r_range),
            "z": [z_min, z_max], "xy_box": list(xy_box) if xy_box is not None else None}
    if gm_l2 is not None:
        crit["lasagna_grad_mag_mean_min"] = gm_min
    else:
        crit["papyrus_envelope_fraction_min"] = env_min
    return {"rows": {str(k): v for k, v in rows.items()}, "n_windows": int(sum(stats.values())), "criteria": crit}


class WindowReader:
    """Reads 128^3 level-0 windows from the CT volume (chunks fetched on demand, optional disk cache)."""

    def __init__(self, vol_l0: ZarrArray):
        self.v = vol_l0

    def chunks_for(self, oz, wins):
        c = self.v.chunks
        return {(a, b, d) for oy, ox in wins for a in range(oz // c[0], (oz + P - 1) // c[0] + 1)
                for b in range(oy // c[1], (oy + P - 1) // c[1] + 1) for d in range(ox // c[2], (ox + P - 1) // c[2] + 1)}

    def read(self, oz, oy, ox):
        return self.v.read(oz, oz + P, oy, oy + P, ox, ox + P)


def load_model(device):
    from hercunet.hercuvit.infer.model import HercuvitSurfaceModel
    model = HercuvitSurfaceModel.load(model_hf=MODEL_HF, device=device, overlap=0.5, with_meshes=True, store_embeddings=False)
    model.net.eval()
    return model


def _forward(model, x_list, device, cuda, voxel_um):
    import torch
    from ..util import amp_dtype
    amp = amp_dtype(device) if cuda else None
    xb = torch.from_numpy(np.stack(x_list, axis=0)).to(device, non_blocking=True)
    with torch.no_grad(), torch.autocast(device_type="cuda" if cuda else "cpu", dtype=amp or torch.float32, enabled=amp is not None):
        _, meshes = model.forward_meshes(xb, voxel_um=voxel_um)
    del xb
    return meshes


def infer_row(model, reader: WindowReader, oz, wins, out_asv, batch, device, voxel_um, frame):
    """HercuViT on all windows of one row -> sheet meshes in an .asv database."""
    import torch
    from hercunet.meshes.asv import AsvWriter
    from hercunet.meshes.extract import MeshSink
    wins = [tuple(w) for w in sorted(map(tuple, wins))]
    reader.v.prefetch(reader.chunks_for(oz, wins))
    writer = AsvWriter(out_asv, frame={"vc_open_data_coordinate_space": frame}, voxel_um=voxel_um, grid_step_um=30.0,
                       metadata={"oz": str(oz), "n_windows": str(len(wins)), "overlap": "0.5"}, overwrite=True)
    sink = MeshSink(writer, downsample=1.0)
    cuda = str(device).startswith("cuda")
    t0, skipped = time.time(), 0
    for b0 in range(0, len(wins), batch):
        x_list, keep = [], []
        for oy, ox in wins[b0:b0 + batch]:
            ct = reader.read(oz, oy, ox)
            if int(ct.max()) < AIR_MAX:
                skipped += 1
                continue
            x_list.append(model.base_input(model.norm_ct(ct), None))
            keep.append((oz, oy, ox))
        if not x_list:
            continue
        try:
            meshes = _forward(model, x_list, device, cuda, voxel_um)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            meshes = [m for x in x_list for m in _forward(model, [x], device, cuda, voxel_um)]
        for origin, mb in zip(keep, meshes):
            sink.add_window(origin, mb)
        del meshes
    n_sheets = sink.n_sheets
    sink.close()
    writer.close()
    dt = time.time() - t0
    return {"oz": oz, "n_windows": len(wins), "skipped_air": skipped, "n_sheets": int(n_sheets), "duration_s": round(dt, 1)}


def run_rows(plan, vol_l0: ZarrArray, rows_dir, device="cuda", batch=4, voxel_um=9.362, frame="volume"):
    os.makedirs(rows_dir, exist_ok=True)
    todo = [int(oz) for oz, w in plan["rows"].items() if w and not os.path.exists(f"{rows_dir}/row_oz{int(oz):05d}.asv")]
    if not todo:
        return []
    model = load_model(device)
    reader = WindowReader(vol_l0)
    out = []
    for oz in sorted(todo):
        dst = f"{rows_dir}/row_oz{oz:05d}.asv"
        tmp = dst.replace(".asv", "_tmp.asv")
        meta = infer_row(model, reader, oz, plan["rows"][str(oz)], tmp, batch, device, voxel_um, frame)
        os.replace(tmp, dst)
        LOG.info(f"HercuViT row z={oz}: {meta['n_windows']} windows, {meta['n_sheets']} sheets, {meta['duration_s']} s")
        out.append(meta)
    return out
