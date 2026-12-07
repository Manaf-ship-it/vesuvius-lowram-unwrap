"""Quality-control figure for `vlu unwrap`: CT cross-sections with the traces of every surface (a sheet jump shows up
as a trace crossing from one bright sheet to the next), surface sizes and measured peak memory."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..tifxyz import read_tifxyz


def surface_traces(surf_root, z0, tol=0.5):
    out = []
    for name in sorted(os.listdir(surf_root)):
        d = os.path.join(surf_root, name)
        if not os.path.exists(os.path.join(d, "x.tif")):
            continue
        X, Y, Z, v, meta = read_tifxyz(d)
        m = v & (np.abs(Z - z0) <= tol)
        out.append((name, X[m], Y[m]))
    return out


def qc_figure(out_dir, vol0, umb, report, n_slices=3, pad=96):
    surf_root = os.path.join(out_dir, "surfaces")
    traces_all, pts = {}, []
    zr = report["box"]["z"]
    zs = [int(z) for z in np.linspace(zr[0] + 96, zr[1] - 96, n_slices)]
    for z0 in zs:
        traces_all[z0] = surface_traces(surf_root, z0)
        for _, x, y in traces_all[z0]:
            if len(x):
                pts.append(np.stack([x, y], 1))
    if not pts:
        return None
    P = np.concatenate(pts)
    x0, y0 = int(P[:, 0].min()) - pad, int(P[:, 1].min()) - pad
    x1, y1 = int(P[:, 0].max()) + pad, int(P[:, 1].max()) + pad
    fig, axs = plt.subplots(1, n_slices, figsize=(6 * n_slices, 6.4))
    cmap = plt.get_cmap("tab20")
    names = sorted({n for t in traces_all.values() for n, _, _ in t})
    for ax, z0 in zip(np.atleast_1d(axs), zs):
        img = vol0.read(z0, z0 + 1, max(0, y0), y1, max(0, x0), x1)[0]
        ax.imshow(img, cmap="gray", extent=(max(0, x0), x1, y1, max(0, y0)))
        for name, x, y in traces_all[z0]:
            if len(x):
                ax.plot(x, y, ".", ms=0.6, color=cmap(names.index(name) % 20))
        ax.set_title(f"z = {z0}")
        ax.set_xticks([]); ax.set_yticks([])
        sb = 1000.0 / report.get("voxel_um", 9.362) * 1.0   # 1 mm in voxels
        ax.plot([max(0, x0) + 20, max(0, x0) + 20 + sb], [y1 - 25, y1 - 25], "w-", lw=3)
        ax.text(max(0, x0) + 20, y1 - 40, "1 mm", color="w", fontsize=9)
    s = report["surfaces"]
    mem = report["memory"]
    txt = (f"{len(s)} surfaces, {sum(r['area_cm2'] for r in s):.2f} cm2 total | peak RSS {mem.get('peak_rss_mb')} MB"
           + (f" | HercuViT process {mem.get('peak_rss_mb_hercuvit_process')} MB" if mem.get("peak_rss_mb_hercuvit_process") else "")
           + (f" | peak VRAM {mem.get('peak_vram_mb')} MB" if mem.get("peak_vram_mb") else ""))
    fig.suptitle(txt, fontsize=11)
    fig.tight_layout()
    f = os.path.join(out_dir, "qc_cross_sections.png")
    fig.savefig(f, dpi=110)
    plt.close(fig)
    return f
