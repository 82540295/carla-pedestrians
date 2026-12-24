"""Pull a window of places out of a Nordland season tarball.

The mirror ships each season as one 13 GiB ``tar.gz`` whose members are named
``spring/images-<index>.png`` in arbitrary order, so a contiguous window of
places cannot be taken by byte range.  This script makes one streaming pass,
keeps the members whose index falls inside the window, and writes them as
``<out>/<index>.png`` so that the same index in two seasons denotes the same
place (which is what ``run_descriptor_compare.py --protocol nordland`` assumes).

    python experiments/vpr_external/extract_nordland_window.py \
        --tar D:/bilm_tip/_dl/nordland/spring.tar.gz \
        --season spring --lo 20000 --hi 20599 \
        --out D:/bilm_tip/data/nordland
"""
from __future__ import annotations

import argparse
import os
import re
import tarfile
import time

DIGITS = re.compile(r"(\d+)")


def index_of(name: str) -> int | None:
    m = DIGITS.search(os.path.basename(name))
    return int(m.group(1)) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar", required=True)
    ap.add_argument("--season", required=True)
    ap.add_argument("--lo", type=int, required=True)
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--list-only", action="store_true",
                    help="print how many members fall in the window, write nothing")
    args = ap.parse_args(argv)

    dest = os.path.join(args.out, args.season)
    os.makedirs(dest, exist_ok=True)
    kept = seen = 0
    t0 = time.time()
    with tarfile.open(args.tar, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            seen += 1
            idx = index_of(member.name)
            if idx is None or idx < args.lo or idx > args.hi:
                continue
            if args.list_only:
                kept += 1
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            with open(os.path.join(dest, f"{idx:06d}.png"), "wb") as fh:
                fh.write(handle.read())
            kept += 1
    print(f"  {args.season}: kept {kept} of {seen} members in "
          f"[{args.lo}, {args.hi}] in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())