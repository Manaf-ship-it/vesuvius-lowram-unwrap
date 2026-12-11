"""`vlu unwrap`: OME-Zarr CT (+ optional lasagna normals and centre line) + box  ->  VC3D tifxyz surfaces.

Without --lasagna the windows are selected on the level-2 CT alone and the sheet affinities carry no orientation gate;
without --umbilicus the centre line is estimated from the CT (convergence of the sheet normals of level-2 slices).

Stages (each one is skipped when its output already exists, so a run can be resumed):
  1. plan       window selection on the level-2 CT (and lasagna gradient magnitude when given)
  2. hercuvit   HercuViT v0 sheet meshes, one .asv database per 64-voxel row (GPU); the process then re-executes
                itself so that the CUDA context and fragmented heap are returned to the system
  3. graph      signed normal affinities (lasagna-gated when given) (sheets loaded two rows at a time) + signed GASP
  4. assemble   flank joining, recruitment, axial / lateral bridging, island and radial-hook pruning
  5. surfaces   intrinsic (z, s) P-spline parameterization at 1 voxel / pixel -> tifxyz + QC figure"""
from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import sys

import numpy as np

from .. import __version__
from .. import umbilicus as umb_mod
from ..tifxyz import write_tifxyz
from ..util import MemoryMonitor, stage, write_json
from ..zarr_http import ZarrArray, open_level, read_text, s3_to_https

LOG = logging.getLogger(__name__)


def lasagna_arrays(lasagna: str):
    """`lasagna` = URL/path of a `<scroll>.lasagna.json` (or of the folder containing it)."""
    src = s3_to_https(lasagna).rstrip("/")
    if not src.endswith(".json"):
        raise ValueError("--lasagna must point at the <scroll>.lasagna.json file of the lasagna predictions")
    meta = json.loads(read_text(src))
    base = src.rsplit("/", 1)[0]
    out = {}
    for ch in ("nx", "ny", "grad_mag"):
        g = meta["groups"][ch]
        if int(g.get("scaledown", 2)) != 2:
            raise ValueError(f"lasagna channel {ch}: expected scaledown 2 (level-2 grid), got {g.get('scaledown')}")
        out[ch] = ZarrArray(f"{base}/{g['zarr']}", max_mem_chunks=0, threads=24)
    return out, float(meta.get("grad_mag_encode_scale", 1000.0))


def _centre_line(args, z_lo, z_hi):
    return umb_mod.centre_line(args.umbilicus, args.volume, z_lo, z_hi, getattr(args, "umbilicus_mode", "normals"))


def _xy_box(args):
    v = [getattr(args, k, None) for k in ("x_min", "x_max", "y_min", "y_max")]
    if all(x is None for x in v):
        return None
    if any(x is None for x in v):
        raise ValueError("--x-min, --x-max, --y-min and --y-max must be given together")
    return tuple(int(x) for x in v)


def run(args):
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    cache = os.path.abspath(args.chunk_cache) if args.chunk_cache else os.path.join(work, "ct_chunks")
    mon = MemoryMonitor().__enter__()
    timings = json.load(open(f"{work}/timings.json")) if os.path.exists(f"{work}/timings.json") else {}

    vol0 = open_level(args.volume, 0, cache_dir=cache, threads=16, max_mem_chunks=64)
    voxel_um = args.voxel_um
    umb, umb_src = _centre_line(args, args.z_min, args.z_max)
    np.savez(f"{work}/centre_line.npz", z=umb[0], x=umb[1], y=umb[2])
    theta = (args.theta_min, args.theta_max)
    r_range = (args.r_min, args.r_max)
    xy_box = _xy_box(args)
    LOG.info(f"centre line: {umb_src}; orientation gate: {'lasagna' if args.lasagna else 'none (CT only)'}")

    # 1. plan --------------------------------------------------------------------------------------------------
    f_plan = f"{work}/plan.json"
    if not os.path.exists(f_plan):
        with stage("plan") as s:
            las, gm_scale = lasagna_arrays(args.lasagna) if args.lasagna else ({"grad_mag": None}, 1000.0)
            ct2 = open_level(args.volume, 2, max_mem_chunks=0, threads=24)
            plan = plan_windows_cli(ct2, las["grad_mag"], args, umb, theta, r_range, gm_scale, xy_box)
            write_json(f_plan, plan)
        timings["plan"] = round(s.dt, 1)
    plan = json.load(open(f_plan))
    LOG.info(f"plan: {plan['n_windows']} windows in {len(plan['rows'])} rows")
    rows = sorted(int(k) for k, v in plan["rows"].items() if v)

    # 2. HercuViT ---------------------------------------------------------------------------------------------
    rows_dir = f"{work}/rows"
    missing = [oz for oz in rows if not os.path.exists(f"{rows_dir}/row_oz{oz:05d}.asv")]
    if missing:
        from .hercuvit import run_rows
        with stage("hercuvit") as s:
            metas = run_rows(plan, vol0, rows_dir, device=args.device, batch=args.batch, voxel_um=voxel_um,
                             frame=args.volume.rstrip("/").split("/")[-1])
        timings["hercuvit"] = round(s.dt, 1)
        timings["hercuvit_peak"] = mon.summary()
        write_json(f"{work}/timings.json", timings)
        write_json(f"{work}/hercuvit_rows.json", metas)
        mon.__exit__()
        if not args.no_reexec:
            LOG.info("HercuViT done: restarting in a fresh process to release GPU / heap memory")
            sys.stdout.flush(); sys.stderr.flush()
            argv = [sys.executable, "-m", "lowram_unwrap.cli"] + sys.argv[1:]
            if os.name == "nt":   # os.execv detaches the process on Windows: run a child and wait for it
                import subprocess
                sys.exit(subprocess.call(argv + ["--no-reexec"]))
            os.execv(sys.executable, argv)
        mon = MemoryMonitor().__enter__()

    # 3. affinities + GASP --------------------------------------------------------------------------------------
    from . import assemble as asm
    f_groups = f"{work}/gasp.json"
    if not os.path.exists(f_groups):
        with stage("graph") as s:
            SH, WIN, nodes, allv = asm.select_sheets(rows_dir, rows, umb, theta, r_range, lazy=True, xy_box=xy_box)
            lo, hi = allv.min(0).astype(int), allv.max(0).astype(int)
            del allv
            if args.lasagna:
                las, gm_scale = lasagna_arrays(args.lasagna)
                lb = asm.LasagnaBox(las["nx"], las["ny"], las["grad_mag"], int(lo[2]) - 8, int(hi[2]) + 8, max(0, int(lo[1]) - 8),
                                    int(hi[1]) + 8, max(0, int(lo[0]) - 8), int(hi[0]) + 8, *umb, gm_scale=gm_scale)
            else:
                lb = asm.NoLas()
            E, CL, st = asm.affinities(SH, WIN, *umb, lb)
            LOG.info(f"affinities: {st['n_edges']} edges" + (f", median angle to lasagna {st['las_med_deg']} deg" if args.lasagna else ", no orientation gate"))
            del lb, SH
            gc.collect()
            lab, G, n_merges = asm.gasp_groups(nodes, WIN, E, CL)
            del E
            ca = [(int(a), int(b)) for a, bs in CL.items() for b in bs if a < b]
            write_json(f_groups, {"labels": {str(k): int(v) for k, v in lab.items()}, "cannot_link": ca,
                                  "windows": {str(k): v for k, v in WIN.items()}, "affinity_stats": st, "n_groups": len(G)})
            LOG.info(f"GASP: {len(G)} groups, largest {max(len(v) for v in G.values())} sheets")
        timings["graph"] = round(s.dt, 1)

    # 4. assembly -----------------------------------------------------------------------------------------------
    f_wraps = f"{work}/wraps.json"
    if not os.path.exists(f_wraps):
        with stage("assemble") as s:
            g = json.load(open(f_groups))
            lab = {int(k): v for k, v in g["labels"].items()}
            CL = {}
            for a, b in g["cannot_link"]:
                CL.setdefault(a, set()).add(b); CL.setdefault(b, set()).add(a)
            from collections import defaultdict
            CL = defaultdict(set, CL)
            SH, WIN, nodes, _ = asm.select_sheets(rows_dir, rows, umb, theta, r_range, lazy=False, xy_box=xy_box)
            G0 = defaultdict(list)
            for sid in SH:
                G0[lab[sid]].append(sid)
            wraps, info = asm.assemble(SH, lab, G0, CL, umb, (float(min(rows)), float(max(rows) + 128)))
            write_json(f_wraps, {"wraps": {k: [int(x) for x in v] for k, v in wraps.items()}, "info": info})
            del SH
            gc.collect()
        timings["assemble"] = round(s.dt, 1)

    # 5. surfaces -----------------------------------------------------------------------------------------------
    wraps = json.load(open(f_wraps))["wraps"]
    surf_dir = os.path.join(out, "surfaces")
    os.makedirs(surf_dir, exist_ok=True)
    with stage("surfaces") as s:
        from . import geometry as geo
        from .assemble import ROW_ID, _unpack, row_path
        import sqlite3
        need = {int(x) for v in wraps.values() for x in v}
        V = {}
        for oz in rows:
            con = sqlite3.connect(f"file:{row_path(rows_dir, oz)}?mode=ro", uri=True)
            for sid, pl in con.execute("SELECT id, payload FROM sheets"):
                gid = (oz // 64) * ROW_ID + int(sid)
                if gid in need:
                    V[gid] = _unpack(pl)
            con.close()
        summary = []
        order = sorted(wraps.items(), key=lambda kv: -len(kv[1]))
        for i, (name, sids) in enumerate(order[:args.max_surfaces]):
            tag = f"wrap_{i + 1:03d}"
            d = os.path.join(surf_dir, tag)
            if os.path.exists(os.path.join(d, "meta.json")):
                summary.append(json.load(open(os.path.join(d, "meta.json"))).get("unwrap", {})); continue
            verts = np.concatenate([V[int(x)] for x in sids])
            tmp = os.path.join(work, "param", tag)
            try:
                X, Y, Z, mv, ms, meta = geo.parameterize_spire_intrinsic_zs(
                    tag, int(sids[0]), verts, *umb, tmp, dz_knot=110.0, ds_knot=args.ds_knot,
                    sig_z1=8.0, sig_s1=14.0, sig_z2=8.0, sig_s2=12.0, max_hole_vox=35.0,
                    border_pad_valid=4.0, border_pad_strict=3.0)
            except Exception as e:   # degenerate wrap (too few slices, ...)
                LOG.info(f"{tag}: parameterization failed ({e!r}), skipped")
                continue
            area = float(ms.sum()) * (voxel_um * 1e-4) ** 2
            if area < args.min_area_cm2:
                shutil.rmtree(tmp, ignore_errors=True)
                continue
            rec = {"name": tag, "n_sheets": len(sids), "area_cm2": round(area, 4), "size_mm": meta["dimensions_mm"],
                   "z_range": meta["z_range_L0"], "inliers": meta["inlier_rate_perp_le_3vox"],
                   "residual_median_vox": meta["res_inlier_perp_med_vox"]}
            write_tifxyz(d, X, Y, Z, mv, step=args.tifxyz_step, extra_meta={"unwrap": rec, "voxel_size_um": voxel_um})
            for m in ("mask_valid.tif", "mask_strict.tif"):
                shutil.copy(os.path.join(tmp, m), os.path.join(d, m))
            shutil.rmtree(tmp, ignore_errors=True)
            summary.append(rec)
            LOG.info(f"{tag}: {rec['area_cm2']} cm2, {rec['size_mm'][0]} x {rec['size_mm'][1]} mm, {len(sids)} sheets")
        del V
    timings["surfaces"] = round(s.dt, 1)
    mon.__exit__()
    peaks = mon.summary()
    if "hercuvit_peak" in timings:
        hp = timings["hercuvit_peak"]
        peaks["peak_rss_mb_hercuvit_process"] = hp.get("peak_rss_mb")
        if "peak_vram_mb" in hp:
            peaks["peak_vram_mb"] = hp["peak_vram_mb"]
    report = {"version": __version__, "volume": args.volume, "voxel_um": voxel_um, "centre_line": umb_src,
              "orientation_gate": "lasagna" if args.lasagna else "none (CT only)", "lasagna": args.lasagna,
              "box": {"z": [args.z_min, args.z_max], "theta_deg": list(theta), "r_vox": list(r_range), "xy": list(xy_box) if xy_box else None}, "n_windows": plan["n_windows"], "timings_s": {k: v for k, v in timings.items() if not k.endswith("_peak")},
              "memory": peaks, "surfaces": summary, "level0_chunks_in_cache": len(os.listdir(vol0.cache_dir)) if vol0.cache_dir and os.path.isdir(vol0.cache_dir) else None}
    write_json(os.path.join(out, "unwrap_report.json"), report)
    if not args.no_qc:
        from .qc import qc_figure
        with stage("qc"):
            qc_figure(out, vol0, umb, report)
    if not args.keep_chunks and not args.chunk_cache:
        shutil.rmtree(cache, ignore_errors=True)
    LOG.info(f"done: {len(summary)} surfaces in {surf_dir}")
    return report


def plan_windows_cli(ct2, gm, args, umb, theta, r_range, gm_scale, xy_box=None):
    from .hercuvit import plan_windows
    return plan_windows(ct2, gm, args.z_min, args.z_max, umb, theta, r_range, ct_min=args.ct_min, gm_min=0.045, gm_scale=gm_scale,
                        xy_box=xy_box)
