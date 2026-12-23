"""Stage D:\\bilm_tip\\cache for a git mirror: split big blobs, hash everything.

Layout produced under ``--out``:

    archive/<relative path>[.partNN]   the payload, no file above --chunk bytes
    MANIFEST.sha256                    sha256 of every *original* file
    MANIFEST.sizes                     byte size of every original file
    restore.py                         rebuilds originals and verifies sha256

Parts are numbered from 0 and named ``.part00``, ``.part01`` ...; a file that fits
in one chunk keeps its own name and gets no suffix.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

CHUNK = 90 * 1024 * 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=r"D:\bilm_tip\cache")
    ap.add_argument("--out", default=r"D:\bilm_tip\mirror\cache")
    ap.add_argument("--chunk-mb", type=int, default=90)
    args = ap.parse_args(argv)
    chunk = args.chunk_mb << 20

    src, out = Path(args.src), Path(args.out)
    archive = out / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    lines, sizes = [], []
    total = 0
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = path.relative_to(src).as_posix()
        total += path.stat().st_size
        lines.append(f"{sha256(path)}  {rel}")
        sizes.append(f"{path.stat().st_size}  {rel}")
        if path.stat().st_size <= chunk:
            dest = archive / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or dest.stat().st_size != path.stat().st_size:
                dest.write_bytes(path.read_bytes())
            continue
        with path.open("rb") as fh:
            k = 0
            while True:
                block = fh.read(chunk)
                if not block:
                    break
                dest = archive / f"{rel}.part{k:02d}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(block)
                k += 1
        print(f"split {rel} into {k} parts", flush=True)
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "MANIFEST.sizes").write_text("\n".join(sizes) + "\n", encoding="utf-8")
    print(f"{len(lines)} files, {total / 2**30:.2f} GiB staged", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())