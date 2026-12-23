"""Rebuild the cache tree from this repository and verify it.

    python restore.py --dest D:\\bilm_tip\\cache

Every file listed in ``MANIFEST.sha256`` is reassembled from ``archive/`` (parts
are concatenated in ``.partNN`` order) and checked against its hash. Exits 1 on
the first mismatch, after listing every file that failed.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", default=r"D:\bilm_tip\cache")
    ap.add_argument("--manifest", default="MANIFEST.sha256")
    ap.add_argument("--archive", default="archive")
    args = ap.parse_args(argv)

    here = Path(__file__).resolve().parent
    dest = Path(args.dest)
    archive = here / args.archive
    bad, ok = [], 0
    for line in (here / args.manifest).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        want, rel = line.split("  ", 1)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        parts = sorted(archive.glob(rel + ".part*"))
        if parts:
            with target.open("wb") as fh:
                for part in parts:
                    with part.open("rb") as src:
                        shutil.copyfileobj(src, fh)
        else:
            single = archive / rel
            if not single.exists():
                bad.append(f"missing {rel}")
                continue
            shutil.copyfile(single, target)
        got = sha256(target)
        if got != want:
            bad.append(f"{rel}: {got[:12]} != {want[:12]}")
        else:
            ok += 1
    print(f"{ok} files verified, {len(bad)} failed")
    for item in bad:
        print("  " + item)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())