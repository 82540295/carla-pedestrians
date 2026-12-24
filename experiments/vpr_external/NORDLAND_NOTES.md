# Nordland, 2026-12-24

Two season tarballs (13.27 GiB spring, 11.09 GiB autumn) were pulled from
`hf-mirror.com`, which now delivers ~8-10 MB/s rather than the 0.1 MiB/s
recorded in the earlier note. A 600-place window (indices 20000-20599) was
extracted from each with `extract_nordland_window.py` (one streaming pass,
~45 s per season) and the tarballs were then deleted.

Run:

```bash
python experiments/vpr_external/run_descriptor_compare.py \
    --protocol nordland --gallery spring --query fall --gate \
    --nordland D:/bilm_tip/data/nordland
```

Result (`results_nordland_spring_fall.json`, `NORDLAND.md`): DINOv2-S R@1/5/10 =
62.5 / 78.3 / 84.7 %, and on the top-10 shortlist the patch term turns 34.6 %
precision at 83.6 % recall into 50.5 % at 53.6 %. The residual profile decays
15.7 -> 10.4 -> 8.6 -> 7.5 -> 6.8 -> 3.9 % across the 0-1, 1-2, 2-3, 3-5, 5-10
and 10+ place bins, i.e. the same monotone decay measured on the CARLA towns,
on a different camera and vehicle and across a season change.

Two caveats for whoever picks this up next. The window is 1.7 % of the route,
so the number is a sample of the crossing rather than the whole of it; widening
it only costs another streaming pass over a tarball that has been deleted, i.e.
another download. And there is no trained-VPR baseline yet: NetVLAD, CosPlace,
MixVPR and AnyLoc need weights that this machine cannot fetch, so the table
compares the descriptor with itself across thresholds and not against the
literature.