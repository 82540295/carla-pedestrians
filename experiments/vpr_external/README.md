# `experiments/vpr_external` — is a generic frozen descriptor enough?

The manuscript uses a frozen DINOv2-S descriptor as the front end. The obvious
referee question is *why not simply use a VPR network that was trained for the
job?* This directory answers it by scoring trained VPR descriptors and the
frozen DINOv2-S under one protocol, on the same frames.

## Files

| file | role |
|---|---|
| `descriptors.py` | encoders: `dinov2s` (518x392, mean-pooled patch tokens), `cosplace`, `eigenplaces` (ResNet50, 2048-d, 320x320, loaded through `torch.hub`) |
| `run_descriptor_compare.py` | two protocols, one metric implementation; writes `results_*.json` + markdown |
| `fetch_nordland.py` | streams a place-ordered window out of the Nordland tarballs (see the bandwidth note) |

## Protocol A — the six sequences of the paper

`--protocol sequences` is the protocol of manuscript Table IV: every
`--stride`-th frame, queries restricted to frames at least 50 m back along the
ground truth, positive if within 10 m (`bilm.vpr.temporal_retrieval`). All
descriptors are scored on exactly the same frame subset. The DINOv2-S pass is
additionally checked against the shipped `slam_results/pr_dinov2s.npy`; the
re-encoding reproduces it at cosine 1.000000 on all six sequences, so the
comparison runs on the same numbers as the manuscript.

```bash
python experiments/vpr_external/run_descriptor_compare.py \
    --protocol sequences --descriptors dinov2s cosplace eigenplaces --stride 5
```

Embeddings are cached per (sequence, stride, descriptor) under
`D:/bilm_tip/cache/vpr_external`, so adding a descriptor to an existing run only
costs that descriptor.

### Fetching the weights (2026-12-23)

`fetch_weights.py` walks a list of GitHub proxies with Range resumption and
verifies the byte count, but on this Windows host `requests` fails GitHub TLS
outright while `curl.exe` succeeds once Windows' certificate-revocation check is
turned off for the transfer:

```bash
curl -L --ssl-no-revoke -o %USERPROFILE%\.cache\torch\hub\checkpoints\ResNet50_2048_eigenplaces.pth \
  https://github.com/gmberton/EigenPlaces/releases/download/v1.0/ResNet50_2048_eigenplaces.pth
```

Releases and sizes (`api.github.com/repos/gmberton/<repo>/releases`):
CosPlace `ResNet50_2048_cosplace.pth` 111 130 367 B, CosPlace
`ResNet50_512_cosplace.pth` 98 541 311 B, EigenPlaces
`ResNet50_2048_eigenplaces.pth` 111 138 056 B. A proxied transfer that ends
larger than these numbers is a mirror that ignored `Range`; re-download rather
than resume. Through `ghproxy.net` the assets arrive at 1-3 MB/s, direct at
similar speed once the revocation check is off, so the whole set costs minutes,
not the hour the Hugging Face CDN would.

## Protocol B — Nordland, cross-season

`--protocol nordland` retrieves a query season against a gallery season with
one-to-one place correspondence (positives = places within `--tolerance`), then
scores the verification stage on the top-10 shortlist exactly as the CARLA
analysis does: cosine gate, patch-agreement gate, and the agreement profile
against place residual.

```bash
python experiments/vpr_external/fetch_nordland.py --seasons spring fall --count 600
python experiments/vpr_external/run_descriptor_compare.py \
    --protocol nordland --gallery spring --query fall --gate
```

### Bandwidth note (2026-12-23)

The public mirror ships each season as one ~11 GB tarball whose members are in
random order, so a 600-place window can only be obtained by streaming and
discarding ~180 MB of the archive per season. On this host the Hugging Face CDN
is throttled to roughly 0.1 MiB/s (`hf-mirror.com` and `cas-bridge.xethub.hf.co`
measured 85-100 KiB/s, `download.pytorch.org` the same, while PyPI is fast), so
one season needs ~30 min and the pair ~1 h with nothing else competing. The
window fetched here is therefore smaller than planned and Protocol B is reported
separately from Protocol A rather than merged with it.

Both protocols write their own markdown so a partially fetched Nordland cannot
silently change the sequence numbers.