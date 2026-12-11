"""Command line: `vlu unwrap ...` and `vlu ink ...` (each usable on its own)."""
from __future__ import annotations

import argparse
import sys

from .util import setup_logging


def _crop(s):
    if not s:
        return None
    a, b = s.split(",")
    r0, r1 = (int(v) for v in a.split(":"))
    c0, c1 = (int(v) for v in b.split(":"))
    return (r0, r1), (c0, c1)


def build_parser():
    p = argparse.ArgumentParser(prog="vlu", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    u = sub.add_parser("unwrap", help="CT box -> VC3D tifxyz surfaces (HercuViT + signed graph + GASP + assembly)")
    u.add_argument("--volume", required=True, help="OME-Zarr CT volume (https:// or s3:// URL of the .zarr group)")
    u.add_argument("--lasagna", help="URL/path of the <scroll>.lasagna.json normal predictions (optional: without it, "
                   "windows are selected on the CT alone and affinities carry no orientation gate)")
    u.add_argument("--umbilicus", help="centre-line JSON (control_points x, y, z); estimated from the CT if omitted")
    u.add_argument("--umbilicus-mode", default="normals", choices=("normals", "mask"),
                   help="centre-line estimate when --umbilicus is omitted: convergence of the sheet normals of level-2 "
                        "slices, degree-1 fit (default) or barycentre of the coarse CT mask")
    u.add_argument("--z-min", type=int, required=True); u.add_argument("--z-max", type=int, required=True)
    u.add_argument("--theta-min", type=float, default=-180.0, help="sector start, degrees, atan2(y - yc, x - xc)")
    u.add_argument("--theta-max", type=float, default=180.0)
    u.add_argument("--r-min", type=float, default=0.0, help="radius range around the centre line, level-0 voxels")
    u.add_argument("--r-max", type=float, default=1e9)
    u.add_argument("--x-min", type=int, help="absolute box in level-0 voxels (give --x-min/--x-max/--y-min/--y-max "
                   "together; windows must lie inside it). Independent of the centre line, can be combined with the sector")
    u.add_argument("--x-max", type=int); u.add_argument("--y-min", type=int); u.add_argument("--y-max", type=int)
    u.add_argument("--ct-min", type=float, default=50.0, help="minimum level-2 CT mean of a window (uint8)")
    u.add_argument("--ds-knot", type=float, default=85.0, help="P-spline knot spacing along the wrap (voxels)")
    u.add_argument("--min-area-cm2", type=float, default=0.05)
    u.add_argument("--max-surfaces", type=int, default=50)
    u.add_argument("--tifxyz-step", type=int, default=1, help="grid step of the written tifxyz (1 = 1 voxel/px)")
    u.add_argument("--voxel-um", type=float, default=None, help="voxel size; parsed from the volume name if omitted")
    u.add_argument("--device", default="cuda"); u.add_argument("--batch", type=int, default=4)
    u.add_argument("--chunk-cache", help="directory for downloaded level-0 chunks (kept; reuse it with `vlu ink`)")
    u.add_argument("--keep-chunks", action="store_true"); u.add_argument("--no-qc", action="store_true")
    u.add_argument("--no-reexec", action="store_true", help="do not restart in a fresh process after HercuViT")
    u.add_argument("--out", required=True); u.add_argument("-v", "--verbose", action="store_true")

    k = sub.add_parser("ink", help="tifxyz surface(s) -> 9 um ink maps with a same-scale reverse control")
    k.add_argument("--volume", required=True, help="OME-Zarr CT volume the surface lives in")
    k.add_argument("--surface", required=True, nargs="+", help="tifxyz folder(s) (local, https:// or s3://) or a folder of them")
    k.add_argument("--umbilicus", help="centre-line JSON; estimated from the CT if omitted (sets the recto direction)")
    k.add_argument("--umbilicus-mode", default="normals", choices=("normals", "mask"),
                   help="centre-line estimate when --umbilicus is omitted (see `vlu unwrap -h`)")
    k.add_argument("--reader", default="f2", choices=("f2", "ik", "studio", "tequilayuen"))
    k.add_argument("--fast", action="store_true", help="single depth, no UV test-time scale (about 4x faster)")
    k.add_argument("--fast-reverse", action="store_true",
                   help="forward at full quality, reverse control in a single pass (one depth, no UV scale, no rotation "
                        "TTA; Studio tile stride 64), still shown on the forward [p50, p99.5] scale")
    k.add_argument("--crop", type=_crop, help="rows r0:r1,cols c0:c1 of the 1-voxel/px grid")
    k.add_argument("--no-align", action="store_true", help="skip the sub-voxel CT ridge registration")
    k.add_argument("--max-surfaces", type=int, default=50)
    k.add_argument("--voxel-um", type=float, default=None)
    k.add_argument("--title", default="")
    k.add_argument("--device", default="cuda")
    k.add_argument("--chunk-cache"); k.add_argument("--keep-chunks", action="store_true")
    k.add_argument("--out", required=True); k.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    setup_logging(args.out, args.verbose)
    if args.cmd == "unwrap":
        from .ink.pipeline import voxel_um_from_name
        args.voxel_um = args.voxel_um or voxel_um_from_name(args.volume, 9.362)
        from .unwrap.pipeline import run
    else:
        from .ink.pipeline import run
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
