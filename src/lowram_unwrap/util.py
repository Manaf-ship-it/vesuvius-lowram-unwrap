"""Logging, memory accounting and small helpers shared by the two sub-commands."""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time

try:                      # not available on native Windows
    import resource
except ImportError:
    resource = None

LOG = logging.getLogger("lowram_unwrap")


def setup_logging(out_dir: str | None, verbose: bool = False):
    fmt = logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for h in list(root.handlers):
        root.removeHandler(h)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(out_dir, "run.log"))
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        root.addHandler(fh)


def mem_available_mb() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def peak_rss_mb() -> float:
    """Peak resident memory of the current process image (Linux VmHWM; reset by exec, unlike ru_maxrss)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    if resource is None:
        return 0.0
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 ** 2 if sys.platform == "darwin" else r / 1024.0   # bytes on macOS, kB on Linux


class MemoryMonitor:
    """Samples RSS of the current process every `period` s; records the peak and the minimum system MemAvailable."""

    def __init__(self, period: float = 0.5):
        self.period = period
        self.peak_rss_mb = 0.0
        self.min_avail_mb = mem_available_mb()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _rss(self):
        try:
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
        except (OSError, AttributeError, ValueError):
            return peak_rss_mb()

    def _run(self):
        while not self._stop.is_set():
            self.peak_rss_mb = max(self.peak_rss_mb, self._rss())
            a = mem_available_mb()
            if a >= 0:
                self.min_avail_mb = min(self.min_avail_mb, a)
            self._stop.wait(self.period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak_rss_mb = max(self.peak_rss_mb, peak_rss_mb())

    def summary(self) -> dict:
        out = {"peak_rss_mb": round(max(self.peak_rss_mb, peak_rss_mb()), 1), "min_mem_available_mb": self.min_avail_mb}
        try:
            import torch
            if torch.cuda.is_available():
                out["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        except Exception:
            pass
        return out


def stage(name: str):
    """Context manager that logs duration and memory of a pipeline stage."""
    class _S:
        def __enter__(self):
            self.t0 = time.time()
            LOG.info(f"[{name}] start (MemAvailable {mem_available_mb()} MB)")
            return self

        def __exit__(self, *exc):
            self.dt = time.time() - self.t0
            LOG.info(f"[{name}] done in {self.dt:.1f} s (peak RSS {peak_rss_mb():.0f} MB, MemAvailable {mem_available_mb()} MB)")
    return _S()


def write_json(path: str, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def amp_dtype(device="cuda"):
    """Autocast dtype for CUDA inference: bfloat16 where the GPU supports it natively (Ampere and newer), float16
    otherwise (e.g. the T4 of free Colab). `VLU_AMP=bf16|fp16|fp32` forces a choice; returns None for fp32 / CPU."""
    import torch
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    mode = os.environ.get("VLU_AMP", "auto").lower()
    if mode in ("fp32", "none", "off"):
        return None
    if mode in ("bf16", "fp16"):
        return torch.bfloat16 if mode == "bf16" else torch.float16
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:     # older torch
        native = torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if native else torch.float16
