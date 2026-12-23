# BILM — IEEE Transactions on Image Processing (TIP) workspace

This branch (`tip`) is the working tree for the **TIP submission** of BILM. It is a
clean rebuild on top of the KBS submission snapshot:

- `hutb` branch / tag `kbs-submission-20261211` — frozen KBS snapshot (do not touch);
- `tip` branch (this one) — TIP workspace: new package, reproduction harness, IEEEtran manuscript skeleton.

## Layout

```
bilm/                     Pure-Python toolkit (sequence I/O, alignment, metrics, loop gates, VPR, stats, manifest)
experiments/
  reproduce_kbs_numbers.py  Re-checks the frozen KBS numbers from the frames-free bundle
  reproduce_report.json     Last run: PASS 218 / FAIL 0 / SKIP 1 / KNOWN_GAP 0
  reference/                Frozen reference numbers (expected_values, se3_metrics, final_metrics)
  vpr_bench/                Sequence-level VPR audit of the frozen descriptor (results + RESULTS.md)
  multiseed_stats/          Repeat-run statistics: Town05 5 repeats + closed-loop 6 repeats (MULTISEED.md)
tests/                    Unit tests (python -m unittest discover -s tests)
paper/                    IEEEtran TIP manuscript skeleton (bilm_tip.tex), cover letter, refs, fig
docs/                     REVISION_MAP.md, TIP_CHECKLIST.md, REPRODUCE_TIP.md
legacy/neuro/             KBS-era code, MATLAB reference implementation and KBS LaTeX sources (read-only reference)
```

## Quick start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v          # 36 tests
python -m bilm evaluate --sequence-dir <bundle>/datasets/Town05Data_IMU_Fusion
python experiments/reproduce_kbs_numbers.py \
    --data-root  <bundle>/datasets \
    --backup-root <bundle>/baselines/_p11_backup_20261014 \
    --json experiments/reproduce_report.json
python experiments/vpr_bench/run_sequence_vpr.py --data-root <bundle>/datasets
python experiments/multiseed_stats/compute_multiseed.py      # no external data needed
```

The VPR command regenerates `experiments/vpr_bench/results_sequence_vpr.json` and
`experiments/vpr_bench/RESULTS.md` (recall@1/5/10 for the frozen DINOv2-S descriptor,
plus an event-level threshold sweep and an in-sample fine-tuned reference). The
multiseed command regenerates `results_multiseed.json` and `MULTISEED.md` from the
per-run CSVs shipped in `experiments/multiseed_stats/data/`.

The frames-free reproduction bundle (235.7 MB, 1026 files) is **not** committed; it
lives on branch `repro-assets-kbs` under `neuro/kbs/repro_assets` (path at that
time: `neuro/kbs/repro_assets`). The local copy `D:\bilm_tip\assets\repro_assets` was
patched on 2026-12-23 (Town05 full-system trajectory, 2026-12-01 KITTI09 re-run,
manifest regenerated: 1066 files). See `docs/REPRODUCE_TIP.md` for extraction
commands, the patch log (§5) and the exact match table.

## Building the manuscript

```bash
cd paper
pdflatex bilm_tip.tex && bibtex bilm_tip && pdflatex bilm_tip.tex && pdflatex bilm_tip.tex
```

`paper/bilm_tip.tex` is a **draft skeleton**: red `[TBD: ...]` markers indicate analyses
that must be produced before submission. See `docs/TIP_CHECKLIST.md`.

## Status in one table

| Item | State |
|---|---|
| `bilm` package + 36 unit tests | done, passing |
| KBS number reproduction from bundle | 218 PASS, 0 FAIL, 1 SKIP, 0 KNOWN_GAP (see `docs/REPRODUCE_TIP.md`) |
| Sequence-level VPR audit on released bundle (paper Table III) | done — `experiments/vpr_bench/RESULTS.md` |
| Repeat-run statistics: Town05 5 repeats + closed-loop 6 repeats (paper Table IV) | done — `experiments/multiseed_stats/MULTISEED.md` |
| IEEEtran TIP skeleton (abstract 193 words, 5 pages draft) | compiles locally, no warnings |
| Remaining TIP experiments: external VPR benchmarks (Nordland, Oxford RobotCar, descriptor baselines), real VIO comparisons, ablations, efficiency, seeds for Town03/07/10HD | **pending** — see `docs/TIP_CHECKLIST.md` |

## Citation

See `CITATION.cff`. The KBS submission is cited as the source of the verified
trajectory numbers; the TIP manuscript is in preparation.