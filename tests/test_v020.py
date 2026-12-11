"""v0.2.0 CPU tests (no network, no GPU): CT-only path (no lasagna gate, centre line from the sheet normals,
CT-only window plan with an absolute box), HTTP Range plane reads, --fast-reverse, and the Colab notebook."""
import json
import os
import re

import numpy as np
import pytest

from lowram_unwrap.cli import build_parser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def spiral_slice(n=400, cy=215.0, cx=190.0, pitch=14.0, turns=11):
    """Synthetic CT slice: an Archimedean spiral of bright 3-px sheets around (cy, cx) on a dark background."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    r = np.hypot(yy - cy, xx - cx); th = np.arctan2(yy - cy, xx - cx)
    phase = (r - pitch * th / (2 * np.pi)) % pitch
    img = np.where((np.abs(phase - pitch / 2) < 1.5) & (r < pitch * turns) & (r > 2 * pitch), 160, 10)
    return img.astype(np.uint8)


def test_nolas_gate_never_orients():
    from lowram_unwrap.unwrap.assemble import NoLas
    n, ok = NoLas().query_point_outward(np.array([10.0, 20.0, 30.0]))
    assert not ok and np.all(n == 0)


def test_otsu_separates_two_modes():
    from lowram_unwrap.umbilicus import otsu_threshold
    rng = np.random.default_rng(1)
    v = np.concatenate([rng.normal(40, 5, 5000), rng.normal(160, 8, 3000)])
    assert 55 < otsu_threshold(v) < 136          # between mode + 3 sigma and mode - 3 sigma


def test_center_from_normals_on_a_spiral():
    from lowram_unwrap.umbilicus import center_from_normals
    (cy, cx), info = center_from_normals(spiral_slice())
    assert abs(cy - 215.0) < 8 and abs(cx - 190.0) < 8, (cy, cx)
    assert info["n_lines"] > 200


class _Arr:
    """Minimal stand-in for a level-2 ZarrArray (shape + read)."""

    def __init__(self, a):
        self.a, self.shape = a, a.shape

    def read(self, z0, z1, y0, y1, x0, x1):
        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), self.a.dtype)
        src = self.a[max(z0, 0):z1, max(y0, 0):y1, max(x0, 0):x1]
        out[:src.shape[0], :src.shape[1], :src.shape[2]] = src
        return out


def test_ct_only_plan_respects_xy_box_and_papyrus():
    from lowram_unwrap.unwrap.hercuvit import plan_windows
    ct = np.zeros((96, 128, 128), np.uint8)            # level 2 -> level 0 box of 384 x 512 x 512
    ct[:, 16:112, 16:112] = spiral_slice(96, 48, 48, pitch=6, turns=8)[None]
    umb = (np.array([0.0, 400.0]), np.array([256.0, 256.0]), np.array([256.0, 256.0]))
    plan = plan_windows(_Arr(ct), None, 0, 384, umb, (-180, 180), (0, 1e9), ct_min=40, xy_box=(128, 384, 64, 448))
    wins = [w for v in plan["rows"].values() for w in v]
    assert plan["n_windows"] == len(wins) > 0 and "papyrus_envelope_fraction_min" in plan["criteria"]
    for oy, ox in wins:
        assert 128 <= ox and ox + 128 <= 384 and 64 <= oy and oy + 128 <= 448


def test_read_plane_uses_http_range(monkeypatch):
    from lowram_unwrap import zarr_http as zh
    C = 8
    vol = (np.arange(2 * C * 2 * C * 2 * C) % 251).astype(np.uint8).reshape(2 * C, 2 * C, 2 * C)
    asked = []

    def fake_get(url, timeout=45.0, retries=5, byte_range=None):
        a, b, c = (int(v) for v in url.rsplit("/", 3)[1:])
        blk = vol[a * C:(a + 1) * C, b * C:(b + 1) * C, c * C:(c + 1) * C].tobytes()
        asked.append(byte_range)
        return (206, blk[byte_range[0]:byte_range[1] + 1]) if byte_range else (200, blk)
    monkeypatch.setattr(zh, "http_get", fake_get)
    arr = zh.ZarrArray.__new__(zh.ZarrArray)
    arr.url, arr.shape, arr.chunks, arr.dtype, arr.fill, arr.sep = "https://h/v.zarr/0", vol.shape, (C, C, C), np.dtype("u1"), 0, "/"
    arr.codec, arr.cache_dir, arr.threads, arr.max_mem = None, None, 2, 0
    plane = arr.read_plane(11, 3, 13, 2, 15)
    assert np.array_equal(plane, vol[11, 3:13, 2:15])
    assert all(r is not None and r[1] - r[0] + 1 == C * C for r in asked)


def test_fast_reverse_single_pass(monkeypatch):
    from lowram_unwrap.ink import nets
    from lowram_unwrap.ink.pipeline import Readers
    calls = []

    def fake_infer(model, vol17, device, patch=256, overlap=0.5, batch_size=12, tta4=True, use_bf16=True):
        calls.append(("infer", tta4, vol17.shape[1]))
        return np.zeros(vol17.shape[1:], np.float32)
    monkeypatch.setattr(nets, "infer_fast_tta4", fake_infer)
    monkeypatch.setattr(nets, "resize_vol17_uv", lambda v, s: (calls.append(("uv", s)), v)[1])
    monkeypatch.setattr(nets, "resize_map_2d", lambda a, H, W: a)
    sv = np.zeros((31, 40, 48), np.uint8)
    for fast_reverse, n_fwd, n_rev in ((False, 6, 2), (True, 6, 1)):
        r = Readers.__new__(Readers)
        r.nets, r.dev, r.fast, r.fast_reverse, r.seconds = nets, "cpu", False, fast_reverse, {}
        calls.clear()
        r._ik_like(["m"], sv)
        infer = [c for c in calls if c[0] == "infer"]
        assert len(infer) == n_fwd + n_rev
        assert all(c[1] for c in infer[:n_fwd])                       # forward: rotation TTA on every pass
        assert all(c[1] != fast_reverse for c in infer[n_fwd:])       # reverse: no TTA only with --fast-reverse
        assert sum(c[0] == "uv" for c in calls) == (3 if fast_reverse else 4)


def test_fast_reverse_studio_stride(monkeypatch):
    from lowram_unwrap.ink import nets
    from lowram_unwrap.ink.pipeline import Readers
    strides = []
    monkeypatch.setattr(nets, "infer_studio_vol16", lambda m, v, d, stride=48, batch_size=4: (strides.append(stride), np.zeros(v.shape[1:], np.float32))[1])

    class _T:   # torch stand-in: predict() only calls torch.cuda.empty_cache()
        class cuda:
            @staticmethod
            def empty_cache():
                pass
    for fast_reverse in (False, True):
        r = Readers.__new__(Readers)
        r.nets, r.torch, r.dev, r.fast, r.fast_reverse, r.seconds, r.m = nets, _T, "cpu", False, fast_reverse, {}, {"studio": None}
        strides.clear()
        r.predict("studio", np.zeros((31, 40, 48), np.uint8))
        assert strides == ([48, 64] if fast_reverse else [48, 48])      # forward always at the validated stride


def test_cli_v020_options():
    p = build_parser()
    u = p.parse_args(["unwrap", "--volume", "v", "--z-min", "0", "--z-max", "512", "--x-min", "100", "--x-max", "900",
                      "--y-min", "50", "--y-max", "700", "--out", "o"])
    assert u.lasagna is None and u.umbilicus is None and u.umbilicus_mode == "normals" and (u.x_min, u.y_max) == (100, 700)
    k = p.parse_args(["ink", "--volume", "v", "--surface", "s", "--out", "o", "--fast-reverse", "--umbilicus-mode", "mask"])
    assert k.fast_reverse and not k.fast and k.umbilicus_mode == "mask"
    from lowram_unwrap.unwrap.pipeline import _xy_box
    assert _xy_box(u) == (100, 900, 50, 700)
    u.y_max = None
    with pytest.raises(ValueError):
        _xy_box(u)


def test_colab_notebook_is_valid():
    path = os.path.join(ROOT, "notebooks", "colab_quickstart.ipynb")
    nb = json.load(open(path, encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["cells"]
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "pip install" in code and "vesuvius-lowram-unwrap" in code
    assert "vlu unwrap" in code and "vlu ink" in code and "qc_cross_sections.png" in code and "plate.png" in code
    cmds = [ln for ln in code.splitlines() if ln.lstrip().startswith("!vlu ")]
    assert cmds and not any("--lasagna" in c or "--umbilicus " in c for c in cmds)   # the notebook runs from the CT alone
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")   # shipped without outputs
    scrolls = set(re.findall(r"PHerc\d{4}[A-Z]?", json.dumps(nb)))
    assert scrolls and scrolls <= {"PHerc0211", "PHerc0343", "PHerc0306B", "PHerc0846A"}, scrolls
