"""Fast CPU tests (no network, no GPU): tifxyz round trip, densification, forward-calibrated scaling, CLI parsing."""
import numpy as np

from lowram_unwrap.cli import build_parser
from lowram_unwrap.ink.pipeline import shared_scale
from lowram_unwrap.tifxyz import densify, read_tifxyz, write_tifxyz


def test_tifxyz_roundtrip(tmp_path):
    H, W = 20, 30
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    X, Y, Z = 100 + xx, 200 + 0 * xx, 300 + yy
    valid = np.ones((H, W), bool); valid[:2] = False
    meta = write_tifxyz(str(tmp_path / "seg"), X, Y, Z, valid, step=2)
    assert meta["format"] == "tifxyz" and meta["scale"] == [0.5, 0.5]
    X2, Y2, Z2, v2, m2 = read_tifxyz(str(tmp_path / "seg"))
    assert X2.shape == (10, 15) and not v2[0].any() and v2[1:].all()
    Xd, Yd, Zd, vd = densify(X2, Y2, Z2, v2, m2["scale"])
    assert Xd.shape == (19, 29)
    assert np.allclose(Xd[vd], (100 + np.arange(29)[None, :].repeat(19, 0))[vd], atol=1e-4)


def test_shared_scale_uses_forward_range():
    rng = np.random.default_rng(0)
    pf = rng.uniform(0.4, 0.8, (64, 64)).astype(np.float32)
    pr = rng.uniform(0.4, 0.5, (64, 64)).astype(np.float32)
    m = np.ones_like(pf, bool)
    nf, nr = shared_scale(pf, pr, m)
    assert nf.max() == 1.0 and nr.max() < 0.2   # the reverse is not stretched onto its own range


def test_cli_parses():
    a = build_parser().parse_args(["ink", "--volume", "v", "--surface", "s", "--out", "o", "--crop", "1:5,2:9"])
    assert a.crop == ((1, 5), (2, 9)) and a.reader == "f2"
    b = build_parser().parse_args(["unwrap", "--volume", "v", "--lasagna", "l.json", "--z-min", "0", "--z-max", "256", "--out", "o"])
    assert b.theta_min == -180.0


def test_chunk_cache_isolated_per_volume_and_level():
    from lowram_unwrap.zarr_http import cache_subdir
    a0 = cache_subdir("https://host/PHerc0211/volumes/A-9.362um.zarr/0")
    a2 = cache_subdir("https://host/PHerc0211/volumes/A-9.362um.zarr/2")
    b0 = cache_subdir("https://host/PHerc0343/volumes/B-8.640um.zarr/0")
    assert len({a0, a2, b0}) == 3 and a0.endswith("_L0") and a2.endswith("_L2")
    # s3:// and https:// spellings of the same array share one folder; a trailing slash does not matter
    assert cache_subdir("s3://vesuvius-challenge-open-data/P/v.zarr/0") == \
        cache_subdir("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/P/v.zarr/0/")


def test_surface_tags_unique_and_informative():
    from lowram_unwrap.ink.pipeline import surface_tags
    t = surface_tags(["https://h/s/segments/A/mesh", "https://h/s/segments/B/mesh/", "s3://b/t/segments/A/mesh",
                      "/w/surfaces/wrap_001", "/x/surfaces/wrap_001"])
    assert t == ["A_mesh", "B_mesh", "A_mesh_2", "wrap_001", "wrap_001_2"]
    assert len(set(t)) == len(t)
