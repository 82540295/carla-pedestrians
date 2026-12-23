# Data mirrors (Tencent Code, group `tipshuju`)

The three datasets the experiments read used to sit on `D:` and are now mirrored
to a private Tencent Code group, because the frames alone are 1.6 GB and the
feature caches another 2.5 GB.

| repo | contents | size | clone |
|---|---|---:|---|
| `tipshuju/shujuji` | CARLA/KITTI frames + trajectory files | 1.6 GB | `git -c core.autocrlf=false clone https://git.code.tencent.com/tipshuju/shujuji.git` |
| `tipshuju/bilm-cache` | DINOv2-S patch tokens, pooled descriptors, external embeddings | 2.5 GB | `git clone https://git.code.tencent.com/tipshuju/bilm-cache.git` |
| `tipshuju/bilm-assets` | frames-free reproduction bundle | 0.25 GB | `git -c core.autocrlf=false clone https://git.code.tencent.com/tipshuju/bilm-assets.git` |

## Restoring a working tree

```powershell
# frames
git -c core.autocrlf=false clone https://git.code.tencent.com/tipshuju/shujuji.git D:\data\frames
# caches (reassembles the split .npy files and checks every sha256)
git clone https://git.code.tencent.com/tipshuju/bilm-cache.git D:\data\bilm-cache
python D:\data\bilm-cache\restore.py --dest D:\bilm_tip\cache
# bundle
git -c core.autocrlf=false clone https://git.code.tencent.com/tipshuju/bilm-assets.git D:\data\assets
python experiments\reproduce_kbs_numbers.py `
    --data-root D:\data\frames\NLM_Repro_Assets_20261128\datasets `
    --backup-root D:\data\assets\repro_assets --json report.json
```

`core.autocrlf=false` is not optional on Windows: the `.txt` trajectories are
stored byte-identically, and a CRLF-converting checkout changes their hash.

## Why the cache is split

Individual blobs above ~100 MB are refused by the server, so `pack_cache.py`
cuts anything larger than 90 MiB into `<name>.part00`, `.part01`, ... and writes
`MANIFEST.sha256` / `MANIFEST.sizes`. `cache_restore.py` concatenates the parts
back and verifies every hash (28 files, 2.47 GiB) before the experiments see it.

## Reproducing the upload

`push_frames.ps1` rebuilds the frame repository in per-sequence commits: a
single 1.6 GB push is dropped by the server ("unexpected disconnect while
reading sideband packet"), while pushes of one sequence (~250 MB) go through.
The same settings (`pack.window=0`, `pack.compression=1`, `http.version=HTTP/1.1`)
apply to every repository here.