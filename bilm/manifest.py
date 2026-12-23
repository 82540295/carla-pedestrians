"""SHA-256 manifest verification for released reproduction bundles."""

from __future__ import annotations

import hashlib
import os
from typing import Dict, List

__all__ = ["sha256_file", "verify_manifest"]


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_manifest(bundle_root: str, manifest: str = "MANIFEST.sha256") -> Dict[str, object]:
    """Check every entry of a ``sha256sum``-style manifest under ``bundle_root``.

    Returns ``{"ok": int, "bad": [rel...], "missing": [rel...]}``.
    """
    manifest_path = os.path.join(bundle_root, manifest)
    ok = 0
    bad: List[str] = []
    missing: List[str] = []
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split(None, 1)
            rel = rel.strip()
            path = os.path.join(bundle_root, rel)
            if not os.path.exists(path):
                missing.append(rel)
                continue
            if sha256_file(path) == digest:
                ok += 1
            else:
                bad.append(rel)
    return {"ok": ok, "bad": bad, "missing": missing}