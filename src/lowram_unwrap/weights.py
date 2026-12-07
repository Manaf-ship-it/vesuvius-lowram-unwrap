"""Third-party model weights: downloaded at run time from their original public locations, verified by SHA-256.
Nothing is redistributed with this package; see THIRD_PARTY_LICENSES.md for each license."""
from __future__ import annotations

import hashlib
import logging
import os
import urllib.request

LOG = logging.getLogger(__name__)

REGISTRY = {
    "ik_clean": {
        "url": "https://huggingface.co/l1t-w1n/argus-v3-ik-clean/resolve/main/argus-v3-surface-ft_ik_clean_step12000.pth",
        "sha256": "6d1d0ebe25a4aabad7f434adb5cdc732fd1b1673c763e07a6969229e83617c60",
        "license": "MIT (l1t-w1n/argus-v3-ik-clean, fine-tune of ruiconte/argus-v3)",
    },
    "studio_soft": {
        "url": "https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors",
        "sha256": "96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90",
        "license": "MIT (priyankaranke/vesuvius-studio-multiscroll-cpt)",
    },
    "tequilayuen_s42": {
        "url": "https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll/resolve/main/production/four_scrolls_scan_transfer_seed42.pth",
        "sha256": "87ad4b751bc914ed8ae22aae1d81ad214712300ec0d0f8966f23d9a80b175364",
        "license": "CC-BY-NC-4.0 (TequilaYuen/vesuvius-ink-9um-cross-scroll) - non-commercial use only",
    },
    "tequilayuen_s43": {
        "url": "https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll/resolve/main/production/four_scrolls_scan_transfer_seed43.pth",
        "sha256": "621e30c86c3d9614473dc71973926e974cc71fb4c4b3fc059eb983c917a93365",
        "license": "CC-BY-NC-4.0 (TequilaYuen/vesuvius-ink-9um-cross-scroll) - non-commercial use only",
    },
    "tequilayuen_s44": {
        "url": "https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll/resolve/main/production/four_scrolls_scan_transfer_seed44.pth",
        "sha256": "51fb85735808bb5e9ab19c673b6867a462db9373c8390eaa7ddb1a0c60fe951a",
        "license": "CC-BY-NC-4.0 (TequilaYuen/vesuvius-ink-9um-cross-scroll) - non-commercial use only",
    },
}


def cache_dir() -> str:
    d = os.environ.get("VLU_WEIGHTS", os.path.join(os.path.expanduser("~"), ".cache", "lowram_unwrap"))
    os.makedirs(d, exist_ok=True)
    return d


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(name: str) -> str:
    """Local path of weight `name` (downloaded once, SHA-256 checked on every call)."""
    e = REGISTRY[name]
    path = os.path.join(cache_dir(), os.path.basename(e["url"]))
    if not os.path.exists(path):
        LOG.info(f"downloading {name} ({e['license']}) from {e['url']}")
        tmp = path + ".part"
        urllib.request.urlretrieve(e["url"], tmp)
        os.replace(tmp, path)
    if e["sha256"]:
        got = sha256_file(path)
        if got != e["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {name}: {got} != {e['sha256']} (delete {path} and retry)")
    return path
