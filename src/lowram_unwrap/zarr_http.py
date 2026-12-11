"""Minimal streaming reader for OME-Zarr v2 arrays served over HTTP(S) (e.g. the public Vesuvius S3 bucket).

Only the chunks that are actually touched are fetched. Chunks can optionally be cached on local disk
(raw uint8, one file per chunk) so that repeated runs do not download them again.
Supports uncompressed chunks and Blosc-compressed chunks (via numcodecs)."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.parse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_TLS = threading.local()


def http_get(url: str, timeout: float = 45.0, retries: int = 5, byte_range=None):
    """GET with a per-thread keep-alive connection. Returns (status, bytes); 403/404/416 return (status, b"").
    `byte_range` = (first, last) requests only those bytes (HTTP Range, status 206)."""
    u = urllib.parse.urlsplit(url)
    path = u.path + (f"?{u.query}" if u.query else "")
    for att in range(retries):
        try:
            conns = getattr(_TLS, "conns", None)
            if conns is None:
                conns = _TLS.conns = {}
            conn = conns.get(u.netloc)
            if conn is None:
                cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
                conn = conns[u.netloc] = cls(u.netloc, timeout=timeout)
            hdr = {"Connection": "keep-alive"}
            if byte_range is not None:
                hdr["Range"] = f"bytes={int(byte_range[0])}-{int(byte_range[1])}"
            conn.request("GET", path, headers=hdr)
            resp = conn.getresponse()
            data = resp.read()
            if resp.status in (200, 206):
                return resp.status, data
            if resp.status in (403, 404, 416):
                return resp.status, b""
        except Exception:
            try:
                _TLS.conns.pop(u.netloc).close()
            except Exception:
                pass
        time.sleep(1.0 * (att + 1))
    raise RuntimeError(f"HTTP GET failed: {url}")


def read_text(url_or_path: str) -> str:
    if url_or_path.startswith(("http://", "https://")):
        st, data = http_get(url_or_path)
        if st != 200:
            raise FileNotFoundError(url_or_path)
        return data.decode()
    with open(url_or_path) as f:
        return f.read()


def s3_to_https(url: str) -> str:
    """s3://bucket/key -> https://bucket.s3.amazonaws.com/key (public buckets only)."""
    if url.startswith("s3://"):
        bucket, _, key = url[5:].partition("/")
        region = "us-east-1" if bucket == "vesuvius-challenge-open-data" else None
        host = f"{bucket}.s3.{region}.amazonaws.com" if region else f"{bucket}.s3.amazonaws.com"
        return f"https://{host}/{key}"
    return url


def cache_subdir(url: str) -> str:
    """Per-array cache folder name, `<volume_slug>_<sha1[:8]>_L<level>`: two volumes (or two levels) sharing one
    --chunk-cache never mix their `a_b_c.bin` files, while `vlu unwrap` and `vlu ink` on the same volume share it."""
    u = s3_to_https(url).rstrip("/")
    parts = u.split("/")
    level = parts[-1] if parts[-1].isdigit() else "x"
    name = parts[-2] if parts[-1].isdigit() and len(parts) > 1 else parts[-1]
    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", name.replace(".zarr", ""))[:48].strip("-") or "volume"
    return f"{slug}_{hashlib.sha1(u.encode()).hexdigest()[:8]}_L{level}"


class ZarrArray:
    """One resolution level of an OME-Zarr v2 array (uint8), read chunk by chunk."""

    def __init__(self, url: str, cache_dir: str | None = None, threads: int = 16, max_mem_chunks: int = 64):
        self.url = s3_to_https(url).rstrip("/")
        meta = json.loads(read_text(f"{self.url}/.zarray"))
        self.shape = tuple(meta["shape"])
        self.chunks = tuple(meta["chunks"])
        self.dtype = np.dtype(meta["dtype"])
        self.fill = meta.get("fill_value") or 0
        self.sep = meta.get("dimension_separator", ".")
        comp = meta.get("compressor")
        self.codec = None
        if comp is not None:
            import numcodecs
            self.codec = numcodecs.get_codec(comp)
        self.cache_dir = os.path.join(cache_dir, cache_subdir(self.url)) if cache_dir else None
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
        self.threads = threads
        self.mem = OrderedDict()
        self.max_mem = max_mem_chunks
        self.lock = threading.Lock()
        self.n_downloaded = 0

    # -- chunk access -------------------------------------------------------------------------------------------
    def _key_url(self, k):
        return f"{self.url}/{self.sep.join(str(int(v)) for v in k)}"

    def _cache_path(self, k):
        return os.path.join(self.cache_dir, "_".join(str(int(v)) for v in k) + ".bin") if self.cache_dir else None

    def _decode(self, raw):
        n = int(np.prod(self.chunks))
        if not raw:
            return np.full(self.chunks, self.fill, dtype=self.dtype)
        buf = self.codec.decode(raw) if self.codec is not None else raw
        arr = np.frombuffer(buf, dtype=self.dtype)
        if arr.size < n:   # partial edge chunk written short
            full = np.full(n, self.fill, dtype=self.dtype); full[:arr.size] = arr; arr = full
        return arr[:n].reshape(self.chunks)

    def fetch(self, k) -> np.ndarray:
        """Chunk k (tuple of chunk indices), from memory LRU, disk cache or HTTP."""
        k = tuple(int(v) for v in k)
        with self.lock:
            if k in self.mem:
                self.mem.move_to_end(k)
                return self.mem[k]
        if any(v < 0 for v in k) or any(v * c >= s for v, c, s in zip(k, self.chunks, self.shape)):
            return np.full(self.chunks, self.fill, dtype=self.dtype)
        p = self._cache_path(k)
        n = int(np.prod(self.chunks)) * self.dtype.itemsize
        if p and os.path.exists(p) and os.path.getsize(p) == n:
            arr = np.fromfile(p, dtype=self.dtype).reshape(self.chunks)
        else:
            st, raw = http_get(self._key_url(k))
            arr = self._decode(raw if st == 200 else b"")
            self.n_downloaded += 1
            if p:
                tmp = f"{p}.{threading.get_ident()}.part"
                arr.tofile(tmp)
                os.replace(tmp, p)
        if self.max_mem > 0:
            with self.lock:
                self.mem[k] = arr
                while len(self.mem) > self.max_mem:
                    self.mem.popitem(last=False)
        return arr

    def prefetch(self, keys):
        """Download (to the disk cache) all chunks in `keys` in parallel. Without a disk cache this is a no-op."""
        if not self.cache_dir:
            return 0
        n = int(np.prod(self.chunks)) * self.dtype.itemsize
        todo = [k for k in sorted(set(keys)) if not (os.path.exists(self._cache_path(k)) and os.path.getsize(self._cache_path(k)) == n)]
        if todo:
            mm, self.max_mem = self.max_mem, 0
            try:
                with ThreadPoolExecutor(max_workers=self.threads) as ex:
                    list(ex.map(self.fetch, todo))
            finally:
                self.max_mem = mm
        return len(todo)

    def read_plane(self, z, y0=0, y1=None, x0=0, x1=None) -> np.ndarray:
        """One z plane [y0,y1) x [x0,x1). For uncompressed C-order chunks served over HTTP only the bytes of that plane
        are requested (one HTTP Range per chunk, 1/128 of the chunk); otherwise the chunks are read whole."""
        y1 = self.shape[1] if y1 is None else y1
        x1 = self.shape[2] if x1 is None else x1
        cz, cy, cx = self.chunks
        if self.codec is not None or not self.url.startswith(("http://", "https://")) or self.dtype.itemsize != 1:
            return self.read(z, z + 1, y0, y1, x0, x1)[0]
        out = np.full((y1 - y0, x1 - x0), self.fill, dtype=self.dtype)
        a, dz = z // cz, z % cz
        keys = [(b, c) for b in range(y0 // cy, (y1 - 1) // cy + 1) for c in range(x0 // cx, (x1 - 1) // cx + 1)]

        def put(k):
            b, c = k
            st, raw = http_get(self._key_url((a, b, c)), byte_range=(dz * cy * cx, (dz + 1) * cy * cx - 1))
            if st == 206 and len(raw) == cy * cx:
                blk = np.frombuffer(raw, dtype=self.dtype).reshape(cy, cx)
            elif st == 200 and len(raw) == cz * cy * cx:   # server ignored the Range header: whole chunk
                blk = np.frombuffer(raw, dtype=self.dtype).reshape(cz, cy, cx)[dz]
            else:                                           # missing chunk (fill value) or unexpected size
                return
            ya, yb = max(y0, b * cy), min(y1, (b + 1) * cy)
            xa, xb = max(x0, c * cx), min(x1, (c + 1) * cx)
            out[ya - y0:yb - y0, xa - x0:xb - x0] = blk[ya - b * cy:yb - b * cy, xa - c * cx:xb - c * cx]
        with ThreadPoolExecutor(max_workers=max(self.threads, 16)) as ex:
            list(ex.map(put, keys))
        return out

    def read(self, z0, z1, y0, y1, x0, x1) -> np.ndarray:
        """Dense box [z0,z1) x [y0,y1) x [x0,x1) (zeros outside the volume)."""
        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.fill, dtype=self.dtype)
        cz, cy, cx = self.chunks
        keys = [(a, b, c) for a in range(z0 // cz, (z1 - 1) // cz + 1) for b in range(y0 // cy, (y1 - 1) // cy + 1)
                for c in range(x0 // cx, (x1 - 1) // cx + 1)]

        def put(k):
            a, b, c = k
            blk = self.fetch(k)
            za, zb = max(z0, a * cz), min(z1, (a + 1) * cz)
            ya, yb = max(y0, b * cy), min(y1, (b + 1) * cy)
            xa, xb = max(x0, c * cx), min(x1, (c + 1) * cx)
            if za < zb and ya < yb and xa < xb:
                out[za - z0:zb - z0, ya - y0:yb - y0, xa - x0:xb - x0] = blk[za - a * cz:zb - a * cz, ya - b * cy:yb - b * cy, xa - c * cx:xb - c * cx]
        with ThreadPoolExecutor(max_workers=self.threads) as ex:
            list(ex.map(put, keys))
        return out


def open_level(root_url: str, level: int, **kw) -> ZarrArray:
    """`root_url` points at an OME-Zarr group (…/volume.zarr); returns resolution level `level`."""
    root = s3_to_https(root_url).rstrip("/")
    if root.split("/")[-1].isdigit():   # already a level
        root = root.rsplit("/", 1)[0]
    return ZarrArray(f"{root}/{level}", **kw)
