"""Refetch individual frames that a block extraction left truncated.

``fetch_kitti_subset.py`` pulls the archive in 16 MiB blocks and inflates every
member inside each block.  A handful of members (about 1.5% of ``image_0``)
come out truncated, which Pillow reports as "image file is truncated" and
OpenCV as "libpng error: Read Error".  Rather than guess at the block logic,
this script detects the broken frames by decoding them and refetches exactly
those members, one byte range each, verifying the decoded image afterwards.

    python tools/data/repair_kitti_frames.py --dest D:/bilm_tip/data/kitti_odom \
        --seqs 00 06
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import zlib

URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_gray.zip"


def read_range(url, start, end):
    tmp = tempfile.mktemp(suffix=".bin")
    try:
        cmd = ["curl.exe", "-s", "-L", "--ssl-no-revoke", "-r", f"{start}-{end}",
               "--max-time", "300", "--connect-timeout", "20", "-o", tmp, url]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"curl rc={res.returncode}")
        with open(tmp, "rb") as fh:
            blob = fh.read()
        if len(blob) != end - start + 1:
            raise RuntimeError(f"short read {len(blob)}/{end - start + 1}")
        return blob
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def repair_one(rec, dest, url):
    off = rec["header_offset"]
    # local file header: 30 bytes + name + extra, then the deflate stream
    head = read_range(url, off, off + 4096)
    if head[:4] != b"PK\x03\x04":
        raise RuntimeError("no local header")
    name_len = int.from_bytes(head[26:28], "little")
    extra_len = int.from_bytes(head[28:30], "little")
    data_start = off + 30 + name_len + extra_len
    blob = read_range(url, data_start, data_start + rec["compress_size"] - 1)
    raw = (blob if rec["compress_type"] == 0
           else zlib.decompress(blob, -15))
    if len(raw) != rec["file_size"]:
        raise RuntimeError(f"size {len(raw)} != {rec['file_size']}")
    out = os.path.join(dest, *rec["name"].split("/"))
    with open(out, "wb") as fh:
        fh.write(raw)
    return out


def is_broken(path):
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.load()
        return False
    except Exception:  # noqa: BLE001
        return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--seqs", nargs="+", default=["00", "05", "06"])
    ap.add_argument("--url", default=URL)
    args = ap.parse_args(argv)

    index_p = os.path.join(args.dest, "_member_index.json")
    with open(index_p) as fh:
        index = {rec["name"]: rec for rec in json.load(fh)}

    fixed = failed = 0
    for seq in args.seqs:
        d = os.path.join(args.dest, "dataset", "sequences", seq, "image_0")
        if not os.path.isdir(d):
            print(f"  {seq}: missing")
            continue
        bad = []
        for name in sorted(os.listdir(d)):
            if name.endswith(".png") and is_broken(os.path.join(d, name)):
                bad.append(f"dataset/sequences/{seq}/image_0/{name}")
        print(f"  {seq}: {len(bad)} broken of {len(os.listdir(d))}")
        for name in bad:
            rec = index.get(name)
            if rec is None:
                print(f"    {name}: not in index")
                failed += 1
                continue
            try:
                repair_one(rec, args.dest, args.url)
                fixed += 1
            except Exception as exc:  # noqa: BLE001
                print(f"    {name}: {exc}")
                failed += 1
    print(f"repaired {fixed}, failed {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())