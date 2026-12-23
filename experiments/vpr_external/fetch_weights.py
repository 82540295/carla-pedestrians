"""Fetch the trained-VPR checkpoints used as baselines, with resume and mirrors.

On this host ``github.com`` release assets fail at the TLS handshake
intermittently, so each request is retried through a list of public
``github.com`` proxies.  Files land in the torch hub cache under the exact
basename that ``torch.hub.load_state_dict_from_url`` looks for, so a later
``torch.hub.load`` finds them and never touches the network.

    python experiments/vpr_external/fetch_weights.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import requests

MIRRORS = ("", "https://ghfast.top/", "https://gh-proxy.com/", "https://ghproxy.net/")

TARGETS = {
    "cosplace": (
        "github.com/gmberton/CosPlace/releases/download/v1.0/ResNet50_2048_cosplace.pth",
        "ResNet50_2048_cosplace.pth",
    ),
    # EigenPlaces builds its backbone from CosPlace's 512-d ResNet50, so that file is a
    # third download the hub would otherwise attempt on its own (against github.com direct).
    "cosplace512": (
        "github.com/gmberton/CosPlace/releases/download/v1.0/ResNet50_512_cosplace.pth",
        "ResNet50_512_cosplace.pth",
    ),
    "eigenplaces": (
        "github.com/gmberton/EigenPlaces/releases/download/v1.0/ResNet50_2048_eigenplaces.pth",
        "ResNet50_2048_eigenplaces.pth",
    ),
}


def fetch(rel_url: str, name: str, root: str, attempts: int = 40) -> str:
    dst = os.path.join(root, name)
    for attempt in range(attempts):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        mirror = MIRRORS[attempt % len(MIRRORS)]
        url = (mirror or "https://") + rel_url
        try:
            r = requests.get(
                url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=90, allow_redirects=True
            )
            if r.status_code == 416:
                print(f"  {name}: already complete", flush=True)
                return dst
            r.raise_for_status()
            total = have + int(r.headers.get("Content-Length", 0))
            t0 = time.time()
            last = 0.0
            with open(dst, "ab") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    have += len(chunk)
                    if time.time() - last > 15:
                        last = time.time()
                        print(
                            f"  {name}: {have / 1e6:.1f}/{total / 1e6:.1f} MB "
                            f"({have / 1e6 / max(time.time() - t0, 1e-9):.2f} MB/s via {mirror or 'direct'})",
                            flush=True,
                        )
            if total and have >= total:
                print(f"  {name}: done at {have / 1e6:.1f} MB", flush=True)
                return dst
        except Exception as exc:  # noqa: BLE001 - keep trying mirrors
            print(f"  retry {attempt} {mirror or 'direct'}: {type(exc).__name__}: {str(exc)[:70]}", flush=True)
            time.sleep(2)
    raise SystemExit(f"gave up on {name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--which", nargs="+", default=["cosplace", "cosplace512", "eigenplaces"], choices=sorted(TARGETS))
    ap.add_argument("--root", default=os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints"))
    args = ap.parse_args(argv)
    os.makedirs(args.root, exist_ok=True)
    for key in args.which:
        rel, name = TARGETS[key]
        print(f"{key}: {name}", flush=True)
        fetch(rel, name, args.root)
    for key in args.which:
        _, name = TARGETS[key]
        p = os.path.join(args.root, name)
        print(f"{name}: {os.path.getsize(p) / 1e6:.1f} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())