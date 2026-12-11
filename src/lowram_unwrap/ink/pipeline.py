"""`vlu ink`: any tifxyz surface -> streamed level-0 surface volume -> CT-ridge registration -> 9 um ink maps.

Default reader F2 = sqrt(n(ik_clean) * n(Studio Soft)), where n() maps the forward prediction's [p50, p99.5]
(inside the surface mask) to [0, 1]. The negative control `rev` (same layers in reversed order, i.e. looking at the
verso side) is mapped with the forward scale - never with its own - so that forward and reverse are directly comparable.
`--fast-reverse` computes that control in a single pass while the forward keeps its full test-time augmentation.
Outputs per surface: f2_fwd.png / f2_rev.png (1:1), fibers.png, plate.png (fibers | forward | reverse, 1 cm bar),
float16 maps (.npy) and metrics.json (stroke-score ratio forward / reverse)."""
from __future__ import annotations

import gc
import json
import logging
import os
import re
import shutil
import time

import numpy as np

from .. import umbilicus as umb_mod
from ..tifxyz import densify, fetch_tifxyz, read_tifxyz
from ..util import MemoryMonitor, stage, write_json
from ..weights import fetch as fetch_weight
from ..zarr_http import open_level
from .surface_volume import export_surface_volume, positions_and_normals

LOG = logging.getLogger(__name__)


def voxel_um_from_name(url, default=None):
    m = re.search(r"(\d+\.\d+)um", url)
    return float(m.group(1)) if m else default


def surface_tags(srcs):
    """One output folder name per --surface: the last path / URL component (no normpath on URLs), `<parent>_mesh`
    when the last component is `mesh`, made unique with _2, _3 ... so that no source is ever overwritten."""
    tags, seen = [], {}
    for i, src in enumerate(srcs):
        parts = [p for p in re.split(r"[/\\]+", src.split("?")[0]) if p and not p.endswith(":")]
        tag = parts[-1] if parts else f"surface_{i:03d}"
        if tag == "mesh" and len(parts) > 1:
            tag = f"{parts[-2]}_mesh"
        tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag) or f"surface_{i:03d}"
        base, n = tag, seen.get(tag, 0)
        while tag in seen:
            n += 1
            tag = f"{base}_{n + 1}"
        seen[base] = n
        seen[tag] = 0
        tags.append(tag)
    return tags


def shared_scale(pf, pr, mask, lo_q=50.0, hi_q=99.5):
    """Forward-calibrated normalisation applied identically to forward and reverse."""
    lo, hi = float(np.percentile(pf[mask], lo_q)), float(np.percentile(pf[mask], hi_q))
    d = max(hi - lo, 1e-6)
    return np.clip((pf - lo) / d, 0, 1).astype(np.float32), np.clip((pr - lo) / d, 0, 1).astype(np.float32)


class Readers:
    """Ink readers. `fast`: forward and reverse in a single pass each (depth +2, no UV scale). `fast_reverse`: forward at
    full quality (depths +1..+3, rotation TTA, UV 1.0/1.15) and the reverse control in a single pass (ik-like readers:
    depth +3, no UV scale, no rotation TTA; Studio: tile stride 64 instead of 48) - a cheaper, slightly noisier reverse,
    still mapped on the forward scale."""

    def __init__(self, names, device, fast=False, fast_reverse=False):
        import torch
        from . import nets
        self.torch, self.nets, self.dev, self.fast, self.fast_reverse = torch, nets, torch.device(device), fast, fast_reverse
        self.seconds = {}
        self.m = {}
        if "ik" in names:
            self.m["ik"], _ = nets.load_ink_model(fetch_weight("ik_clean"), device=self.dev)
        if "studio" in names:
            from safetensors.torch import load_file
            st = nets.DeepResidualUNet(deeper=False)
            st.load_state_dict(load_file(fetch_weight("studio_soft"), device="cpu"), strict=True)
            self.m["studio"] = st.eval().to(self.dev)
        if "tequilayuen" in names:
            ens = []
            for s in (42, 43, 44):
                ck = torch.load(fetch_weight(f"tequilayuen_s{s}"), map_location="cpu", weights_only=True)
                sd = {k.replace("module.", ""): v.float() for k, v in ck["model"].items() if ".all_modules." not in k}
                net = nets.OfficialInkNet("attn_max")
                mi, un = net.load_state_dict(sd, strict=False)
                assert not mi and not un
                ens.append(net.to(self.dev).eval())
            self.m["tequilayuen"] = ens

    def _ik_like(self, models, sv):
        nets = self.nets
        H, W = sv.shape[1:]

        def one(vol17, quick=False):
            outs = []
            for m in models:
                p = nets.infer_fast_tta4(m, vol17, device=self.dev, patch=256, overlap=0.5, batch_size=12, tta4=not quick)
                if not (self.fast or quick):   # UV scale test-time augmentation: 0.5 * (1.00x + 1.15x)
                    pz = nets.infer_fast_tta4(m, nets.resize_vol17_uv(vol17, 1.15), device=self.dev, patch=256, overlap=0.5,
                                              batch_size=12, tta4=True)
                    p = 0.5 * (p + nets.resize_map_2d(pz, H, W))
                outs.append(p)
            return np.mean(outs, axis=0)
        dzs = (2,) if self.fast else (1, 2, 3)
        t0 = time.time()
        fwd = np.mean([one(nets.slice_17_from_31(sv, dz, reverse=False)) for dz in dzs], axis=0)
        t1 = time.time()
        rev = one(nets.slice_17_from_31(sv, dzs[-1], reverse=True), quick=self.fast_reverse and not self.fast)
        self._t = (t1 - t0, time.time() - t1)
        return fwd.astype(np.float32), rev.astype(np.float32)

    def predict(self, name, sv):
        nets = self.nets
        if name == "ik":
            out = self._ik_like([self.m["ik"]], sv)
        elif name == "tequilayuen":
            out = self._ik_like(self.m["tequilayuen"], sv)
        elif name == "studio":
            st = self.m["studio"]
            t0 = time.time()
            fwd = nets.infer_studio_vol16(st, np.ascontiguousarray(sv[10:26]), self.dev, stride=48, batch_size=4)
            t1 = time.time()
            rev_stride = 64 if (self.fast_reverse and not self.fast) else 48   # fewer, still overlapping 96-px tiles
            rev = nets.infer_studio_vol16(st, np.ascontiguousarray(sv[23:7:-1]), self.dev, stride=rev_stride, batch_size=4)
            self._t = (t1 - t0, time.time() - t1)
            out = (fwd.astype(np.float32), rev.astype(np.float32))
        else:
            raise ValueError(name)
        self.seconds[name] = {"forward": round(self._t[0], 1), "reverse": round(self._t[1], 1)}
        self.torch.cuda.empty_cache()
        return out


def load_surface(src, work, crop=None):
    """Returns X, Y, Z (1 voxel / px), `geo` (points with valid coordinates) and the analysis masks `valid`, `strict`.
    Dense surfaces written by `vlu unwrap` carry mask_valid / mask_strict files; for other tifxyz both masks are
    derived from the coordinate validity."""
    from scipy import ndimage as ndi
    from ..tifxyz import read_mask
    d = fetch_tifxyz(src, os.path.join(work, "tifxyz_src"))
    X, Y, Z, geo, meta = read_tifxyz(d)
    dense = float(np.ravel(meta.get("scale", [1.0]))[0]) == 1.0
    X, Y, Z, geo = densify(X, Y, Z, geo, meta.get("scale", [1.0, 1.0]))
    mv = read_mask(d, "mask_valid.tif") if dense else None
    ms = read_mask(d, "mask_strict.tif") if dense else None
    valid = geo & mv if mv is not None and mv.shape == geo.shape else geo.copy()
    strict = valid & ms if ms is not None and ms.shape == geo.shape else ndi.binary_erosion(valid, iterations=3)
    if crop:
        (r0, r1), (c0, c1) = crop
        X, Y, Z, geo, valid, strict = (A[r0:r1, c0:c1] for A in (X, Y, Z, geo, valid, strict))
    return X, Y, Z, geo, valid, strict


_CENTRE_CACHE = {}


def _estimated_centre(volume, Z, geo, mode):
    """Centre line from the CT for the z range of one surface (cached per 256-voxel z band)."""
    zs = Z[geo]
    zlo, zhi = float(np.percentile(zs, 1)), float(np.percentile(zs, 99))
    key = (volume, mode, int(zlo // 256), int(zhi // 256))
    if key not in _CENTRE_CACHE:
        (zz, xx, yy), src = umb_mod.centre_line(None, volume, zlo - 64, zhi + 64, mode)
        _CENTRE_CACHE[key] = ((zz, xx, yy), src)
    return _CENTRE_CACHE[key]


def run_one(args, src, out, readers, vol0, umb, voxel_um):
    os.makedirs(out, exist_ok=True)
    X, Y, Z, geo, valid, strict = load_surface(src, out, args.crop)
    H, W = X.shape
    LOG.info(f"surface {src}: {H} x {W} px at 1 voxel/px, {valid.mean() * 100:.1f} % valid")
    centre_src = getattr(args, "umbilicus", None) or "CT mask barycentre (whole scroll)"
    if umb is None:
        umb, centre_src = _estimated_centre(args.volume, Z, geo, "normals")
    P32, N32, _ = positions_and_normals(X, Y, Z, geo, umb)
    del X, Y, Z
    with stage("surface volume"):
        sv, n_chunks = export_surface_volume(vol0, P32, N32, None, geo)
    if not args.no_align:
        from . import nets
        with stage("ridge registration"):
            rs, cs, ks, ws, _, n_blk = nets.detect_ct_ridge_grid(sv, valid, step=20)
            if len(ks) >= 12:
                dk, fit = nets.fit_delta_k_pspline_huber(rs, cs, ks, ws, H, W, valid, knot_step=20.0, max_grad_lim=0.12)
                del sv
                gc.collect()
                sv, _ = export_surface_volume(vol0, P32, N32, dk.astype(np.float32), geo)
                LOG.info(f"ridge offset |dk| median {np.median(np.abs(dk[valid])):.2f} vox on {len(ks)}/{n_blk} blocks")
            else:
                LOG.info("too few ridge observations: registration skipped")
    del P32, N32
    np.save(os.path.join(out, "fibers_k0.npy"), sv[14:17].mean(0).astype(np.uint8))
    preds = {}
    readers.seconds = {}
    for name in readers.m:
        with stage(f"reader {name}"):
            pf, pr = readers.predict(name, sv)
        preds[name] = shared_scale(pf, pr, strict)
    fibers = sv[14:17].mean(0)
    del sv
    gc.collect()
    if args.reader == "f2":
        ff = np.sqrt(preds["ik"][0] * preds["studio"][0]); fr = np.sqrt(preds["ik"][1] * preds["studio"][1])
    else:
        ff, fr = preds[args.reader]
    ff, fr = np.where(valid, ff, 0), np.where(valid, fr, 0)
    from . import nets
    sf = float(nets.stroke_sharpness_metrics(ff, strict)["stroke_score"])
    sr = float(nets.stroke_sharpness_metrics(fr, strict)["stroke_score"])
    np.save(os.path.join(out, f"{args.reader}_fwd.npy"), ff.astype(np.float16))
    np.save(os.path.join(out, f"{args.reader}_rev.npy"), fr.astype(np.float16))
    from .plate import save_maps
    save_maps(out, fibers, ff, fr, valid, voxel_um, args.reader, title=args.title or os.path.basename(out))
    m = {"surface": src, "reader": args.reader, "shape": [H, W], "area_cm2": round(float(valid.sum()) * (voxel_um * 1e-4) ** 2, 4),
         "stroke_score_fwd": round(sf, 5), "stroke_score_rev": round(sr, 5), "stroke_ratio_fwd_rev": round(sf / max(sr, 1e-9), 3),
         "level0_chunks": n_chunks, "registration": not args.no_align, "fast": bool(args.fast),
         "fast_reverse": bool(getattr(args, "fast_reverse", False)), "reader_seconds": dict(readers.seconds), "centre_line": centre_src}
    write_json(os.path.join(out, "metrics.json"), m)
    LOG.info(f"stroke ratio forward / reverse = {m['stroke_ratio_fwd_rev']}")
    return m


def run(args):
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    voxel_um = args.voxel_um or voxel_um_from_name(args.volume, 9.362)
    cache = os.path.abspath(args.chunk_cache) if args.chunk_cache else os.path.join(out, "ct_chunks")
    with MemoryMonitor() as mon:
        vol0 = open_level(args.volume, 0, cache_dir=cache, threads=16, max_mem_chunks=32)
        srcs = []
        for s in args.surface:
            if os.path.isdir(s) and not os.path.exists(os.path.join(s, "x.tif")):
                srcs += sorted(os.path.join(s, d) for d in os.listdir(s) if os.path.exists(os.path.join(s, d, "x.tif")))
            else:
                srcs.append(s)
        mode = getattr(args, "umbilicus_mode", "normals")
        if args.umbilicus:
            umb = umb_mod.load_control_points(args.umbilicus)
        elif mode == "mask":
            est = umb_mod.estimate_from_mask(args.volume, n_heights=5)
            umb = tuple(np.array([p[k] for p in est["control_points"]]) for k in ("z", "x", "y"))
        else:
            umb = None    # estimated per surface from the CT slices it spans
        names = {"f2": ("ik", "studio"), "ik": ("ik",), "studio": ("studio",), "tequilayuen": ("tequilayuen",)}[args.reader]
        readers = Readers(names, args.device, fast=args.fast, fast_reverse=getattr(args, "fast_reverse", False))
        res = []
        srcs = srcs[:args.max_surfaces]
        t_all = time.time()
        for s, tag in zip(srcs, surface_tags(srcs)):
            res.append(run_one(args, s, os.path.join(out, tag), readers, vol0, umb, voxel_um))
        t_all = time.time() - t_all
    rep = {"volume": args.volume, "voxel_um": voxel_um, "surfaces": res, "memory": mon.summary(),
           "chunks_downloaded_l0": vol0.n_downloaded, "seconds_all_surfaces": round(t_all, 1),
           "fast": bool(args.fast), "fast_reverse": bool(getattr(args, "fast_reverse", False))}
    write_json(os.path.join(out, "ink_report.json"), rep)
    if not args.keep_chunks and not args.chunk_cache:
        shutil.rmtree(cache, ignore_errors=True)
    LOG.info(f"peak RSS {rep['memory'].get('peak_rss_mb')} MB, peak VRAM {rep['memory'].get('peak_vram_mb')} MB")
    return rep
