"""Pull selected members out of a remote zip over HTTP ranges.

KITTI ships its odometry grayscale frames as one 22 GB zip, but the TIP audit
only needs ``image_0`` of a few sequences -- roughly a quarter of the bytes and
a fifth of the requests.  Downloading the whole archive on a slow link is
painful and wastes 16 GB of transfer, so this script reads the central
directory with range requests, then fetches each wanted member by its byte
offset, coalescing neighbours into a few large transfers.

Usage:
    python tools/data/fetch_kitti_subset.py \
        --url https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_gray.zip \
        --dest D:/bilm_tip/data/kitti_odom \
        --want dataset/sequences/00/image_0 dataset/sequences/05/image_0 \
               dataset/sequences/06/image_0

Members are written to ``<dest>/<member path>``, so the result has the same
layout as unpacking the archive, minus the sequences we skipped.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from urllib.request import Request, urlopen

CHUNK = 1 << 20


class HttpFile:
    """Minimal seekable read-only file over HTTP ranges (enough for zipfile).

    ``zipfile`` walks the central directory in small reads; without a read-ahead
    block every one of those would be its own throttled request, so a 4 MiB
    block cache sits in front of the wire.
    """

    BLOCK = 4 << 20

    def __init__(self, url: str, ssl_unverified: bool = True):
        self.url = url
        req = Request(url, method="HEAD")
        with urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self._ctx = None
        self._cache = (0, b"")
        if ssl_unverified:
            import ssl

            self._ctx = ssl.create_default_context()
            self._ctx.check_hostname = False
            self._ctx.verify_mode = ssl.CERT_NONE

    def _block(self, off: int) -> bytes:
        start, data = self._cache
        if start <= off < start + len(data):
            return data
        start = (off // self.BLOCK) * self.BLOCK
        end = min(start + self.BLOCK, self.size) - 1
        self._cache = (start, fetch_range(self.url, start, end,
                                          ssl_unverified=self._ctx is not None))
        return self._cache[1]

    def seek(self, off: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0:
            return b""
        out = bytearray()
        while n > 0 and self.pos < self.size:
            blk = self._block(self.pos)
            off = self.pos - (self.pos // self.BLOCK) * self.BLOCK
            take = min(n, len(blk) - off)
            if take <= 0:
                break
            out += blk[off:off + take]
            self.pos += take
            n -= take
        return bytes(out)

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True


def fetch_range(url: str, start: int, end: int, ssl_unverified=True) -> bytes:
    """Inclusive byte range, retried a few times.

    ``curl.exe`` is used rather than urllib: on this network a half-open socket
    keeps urllib blocked past any sane timeout, while curl's ``--max-time``
    fails fast and lets the retry logic move on.  ``--ssl-no-revoke`` works
    around the broken certificate revocation check on Windows.
    """
    import subprocess
    import tempfile

    last = None
    for attempt in range(8):
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(suffix=".part")
            os.close(fd)
            cmd = ["curl.exe", "-s", "-L", "--ssl-no-revoke",
                   "-r", f"{start}-{end}", "--max-time", "600",
                   "--connect-timeout", "20", "-o", tmp, url]
            res = subprocess.run(cmd, capture_output=True)
            size = os.path.getsize(tmp)
            want = end - start + 1
            if res.returncode == 0 and size == want:
                with open(tmp, "rb") as fh:
                    return fh.read()
            last = f"curl rc={res.returncode} got {size}/{want}"
        except Exception as exc:  # noqa: BLE001
            last = repr(exc)
        finally:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
        time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"range {start}-{end} failed: {last}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--want", nargs="+", required=True,
                    help="member path prefixes, e.g. dataset/sequences/00/image_0")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--refresh-index", action="store_true",
                    help="re-read the remote central directory instead of the cached index")
    args = ap.parse_args(argv)

    import zipfile

    index_p = os.path.join(args.dest, "_member_index.json")
    members = []
    if os.path.exists(index_p) and not args.refresh_index:
        import json as _json

        with open(index_p) as fh:
            raw = _json.load(fh)
        for rec in raw:
            if not any(rec["name"].startswith(p) for p in args.want):
                continue
            zi = zipfile.ZipInfo(rec["name"])
            zi.header_offset = rec["header_offset"]
            zi.compress_size = rec["compress_size"]
            zi.compress_type = rec["compress_type"]
            zi.file_size = rec["file_size"]
            members.append(zi)
        print(f"  index cache: {len(members)} members", flush=True)
    else:
        print(f"indexing {args.url}", flush=True)
        hf = HttpFile(args.url)
        print(f"  archive is {hf.size / 2**30:.1f} GiB", flush=True)
        zf = zipfile.ZipFile(hf)
        allinfo = zf.infolist()
        import json as _json

        with open(index_p, "w") as fh:
            _json.dump([{"name": i.filename, "header_offset": i.header_offset,
                         "compress_size": i.compress_size,
                         "file_size": i.file_size,
                         "compress_type": i.compress_type} for i in allinfo], fh)
        members = [i for i in allinfo
                   if not i.is_dir() and any(i.filename.startswith(p) for p in args.want)]
    members.sort(key=lambda i: i.header_offset)
    print(f"  {len(members)} members wanted, "
          f"{sum(i.compress_size for i in members) / 2**30:.2f} GiB of data", flush=True)
    if not members:
        print("nothing matched", file=sys.stderr)
        return 2

    os.makedirs(args.dest, exist_ok=True)

    # Group members into blocks of at most ~48 MiB of payload.  Each block
    # starts on a member header, so it can be fetched and parsed on its own.
    blocks = []
    cur, cur_bytes, prev_end = [], 0, None
    for m in members:
        need = 30 + len(m.orig_filename.encode()) + len(m.extra) + m.compress_size
        # a big gap means unrelated sequences sit in between: never drag them
        # along just to keep a run contiguous
        far = prev_end is not None and m.header_offset - prev_end > (4 << 20)
        if cur and (cur_bytes + need > (16 << 20) or far):
            blocks.append(cur)
            cur, cur_bytes = [], 0
        cur.append(m)
        cur_bytes += need
        prev_end = m.header_offset + need
    if cur:
        blocks.append(cur)
    print(f"  {len(blocks)} blocks", flush=True)

    def block_span(blk):
        start = blk[0].header_offset
        last = blk[-1]
        end = last.header_offset + 30 + len(last.orig_filename.encode()) + \
            len(last.extra) + last.compress_size
        return start, end

    todo = []
    for blk in blocks:
        outs = [os.path.join(args.dest, *m.filename.split("/")) for m in blk]
        if args.skip_existing and all(os.path.exists(o) for o in outs):
            continue
        todo.append(blk)
    total_bytes = sum(b - a for a, b in (block_span(b) for b in todo))
    print(f"  {len(todo)} blocks to fetch, {total_bytes / 2**30:.2f} GiB on the wire",
          flush=True)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    done_bytes = 0
    t0 = time.time()
    failed = []

    def fetch_one(blk):
        a, b = block_span(blk)
        return blk, fetch_range(args.url, a, b - 1)

    # a handful of connections keeps the aggregate throughput above what a
    # single throttled stream delivers, without tripping server-side limits.
    # Blocks are written as they arrive: one slow range must not hold back the
    # ones that already landed.
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(fetch_one, blk) for blk in todo]
        for fut in as_completed(futures):
            try:
                blk, blob = fut.result()
            except Exception as exc:  # noqa: BLE001
                failed.append(repr(exc))
                print(f"  ! block failed: {exc}", flush=True)
                continue
            a, _ = block_span(blk)
            done_bytes += len(blob)
            for m in blk:
                rel = m.header_offset - a
                if blob[rel:rel + 4] != b"PK\x03\x04":
                    print(f"  ! bad local header for {m.filename}", flush=True)
                    continue
                name_len = int.from_bytes(blob[rel + 26:rel + 28], "little")
                extra_len = int.from_bytes(blob[rel + 28:rel + 30], "little")
                data_start = rel + 30 + name_len + extra_len
                payload = blob[data_start:data_start + m.compress_size]
                try:
                    if m.compress_type == zipfile.ZIP_STORED:
                        raw = payload
                    elif m.compress_type == zipfile.ZIP_DEFLATED:
                        raw = zlib.decompress(payload, -15)
                    else:
                        print(f"  ! unsupported compression for {m.filename}", flush=True)
                        continue
                except zlib.error as exc:
                    print(f"  ! inflate failed for {m.filename}: {exc}", flush=True)
                    continue
                if m.filename.endswith("/"):   # directory entry, nothing to write
                    continue
                out = os.path.join(args.dest, *m.filename.split("/"))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "wb") as fh:
                    fh.write(raw)
            el = time.time() - t0
            rate = done_bytes / max(el, 1) / 1e6
            print(f"  {done_bytes / 2**30:.2f} / {total_bytes / 2**30:.2f} GiB "
                  f"({rate:.3f} MB/s)", flush=True)

    if failed:
        print(f"{len(failed)} blocks failed; rerun to retry them", file=sys.stderr)
        return 1
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())