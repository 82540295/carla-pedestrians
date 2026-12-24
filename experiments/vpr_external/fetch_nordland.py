"""Fetch a place-ordered window of the Nordland seasons from a streaming tarball.

The public Nordland mirror (``Somayeh-h/Nordland`` on the Hugging Face Hub)
ships one ~11 GB ``tar.gz`` per season, with the images stored in **random**
order inside the archive and no index in the names.  Downloading a season to
keep 1 200 frames is therefore wasteful, and byte-range requests cannot help
because gzip cannot be entered at an offset.  This script streams the archive,
decompresses it on the fly, and keeps only the members that belong to the place
window requested on the command line, so peak disk usage is the window itself.

The place ordering comes from ``dataset_imageNames/nordland_imageNames.txt``:
line *k* of that file is the image for place *k*, and the same line applies to
every season, which is what makes cross-season retrieval well posed.

Example
-------
    python experiments/vpr_external/fetch_nordland.py \
        --seasons spring fall --start 12000 --count 1200 \
        --out D:/bilm_tip/data/nordland

Writes ``<out>/<season>/images-XXXXX.png`` (centre-cropped to 4:3 and resized,
640x480 by default) plus ``<out>/places.json`` with the place index of every
kept frame.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import requests
from PIL import Image

MIRROR = "https://hf-mirror.com/datasets/Somayeh-h/Nordland/resolve/main"
NAMES_URL = f"{MIRROR}/dataset_imageNames/nordland_imageNames.txt"
TAR_URL = MIRROR + "/data/{season}.tar.gz"


def load_places(start: int, count: int) -> list[str]:
    """Return the ``count`` image names starting at place ``start``."""
    resp = requests.get(NAMES_URL, timeout=120)
    resp.raise_for_status()
    names = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
    if start + count > len(names):
        raise SystemExit(f"window {start}+{count} exceeds the {len(names)} places listed")
    return names[start : start + count]


def to_4x3(img: Image.Image, width: int, height: int) -> Image.Image:
    """Centre-crop to the target aspect ratio, then resize."""
    target = width / height
    w, h = img.size
    if w / h > target:  # too wide
        new_w = int(round(h * target))
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    else:
        new_h = int(round(w / target))
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))
    return img.resize((width, height), Image.BICUBIC)


def fetch_season(
    season: str,
    wanted: dict[str, int],
    out_dir: Path,
    width: int,
    height: int,
    deadline_s: float | None,
) -> dict[str, int]:
    """Stream one season and keep the members named in ``wanted``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    url = TAR_URL.format(season=season)
    t0 = time.time()
    kept = 0
    seen = 0
    bytes_read = 0
    missing = set(wanted)

    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        stream = _CountingStream(resp.raw, on_read=lambda n: None)
        buffered = io.BufferedReader(stream, buffer_size=1 << 20)
        tar = tarfile.open(fileobj=buffered, mode="r|gz")
        for member in tar:
            if not member.isfile():
                continue
            seen += 1
            base = Path(member.name).name
            if base not in wanted:
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            img = Image.open(io.BytesIO(handle.read())).convert("RGB")
            to_4x3(img, width, height).save(out_dir / base, optimize=True)
            kept += 1
            missing.discard(base)
            if kept % 100 == 0:
                el = time.time() - t0
                frac = stream.n / total if total else float("nan")
                print(
                    f"  {season}: {kept}/{len(wanted)} kept, "
                    f"{stream.n / 2**30:.2f}/{total / 2**30:.2f} GiB streamed "
                    f"({frac:.0%}), {el:.0f}s",
                    flush=True,
                )
            if not missing:
                break
            if deadline_s and time.time() - t0 > deadline_s:
                print(f"  {season}: deadline hit at {kept} frames", flush=True)
                break
    print(
        f"  {season}: kept {kept}/{len(wanted)}, streamed {stream.n / 2**30:.2f} GiB "
        f"in {time.time() - t0:.0f}s",
        flush=True,
    )
    return {"kept": kept, "seen": seen, "bytes": stream.n, "missing": len(missing)}


class _CountingStream:
    """Byte counter around an HTTP response body, for progress reporting."""

    def __init__(self, raw, on_read=None):
        self._raw = raw
        self.n = 0
        self._on_read = on_read

    def read(self, size: int = -1) -> bytes:
        chunk = self._raw.read(size)
        self.n += len(chunk)
        return chunk

    # io.BufferedReader only needs these three to operate on the wrapper
    def readable(self) -> bool:
        return True

    def readinto(self, buf) -> int:
        data = self.read(len(buf))
        n = len(data)
        buf[:n] = data
        return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seasons", nargs="+", default=["spring", "fall"])
    ap.add_argument("--start", type=int, default=12000, help="first place index (0-based)")
    ap.add_argument("--count", type=int, default=1200, help="number of places to keep")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out", default="D:/bilm_tip/data/nordland")
    ap.add_argument("--deadline", type=float, default=None, help="seconds per season")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = load_places(args.start, args.count)
    wanted = {name: args.start + i for i, name in enumerate(names)}
    print(f"window: places {args.start}..{args.start + args.count - 1} ({len(names)} frames)")

    report = {"start": args.start, "count": args.count, "size": [args.width, args.height], "seasons": {}}
    for season in args.seasons:
        report["seasons"][season] = fetch_season(
            season, wanted, out / season, args.width, args.height, args.deadline
        )

    places = {
        "note": "place index -> image name, shared by every season",
        "start": args.start,
        "names": names,
    }
    (out / "places.json").write_text(json.dumps(places, indent=1))
    (out / "fetch_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())