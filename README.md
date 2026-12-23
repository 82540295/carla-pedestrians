# BILM — IEEE Transactions on Image Processing (TIP) workspace

This branch (`tip`) is the working tree for the **TIP submission** of BILM. It is a
clean rebuild on top of the KBS submission snapshot:

- `hutb` branch / tag `kbs-submission-20261211` — frozen KBS snapshot (do not touch);
- `tip` branch (this one) — TIP workspace: new package, reproduction harness, IEEEtran manuscript skeleton.

## Layout

```
bilm/                     Pure-Python toolkit (sequence I/O, alignment, metrics, loop gates, manifest)
experiments/
  reproduce_kbs_numbers.py  Re-checks the frozen KBS numbers from the frames-free bundle
  reproduce_report.json     Last run: PASS 190 / FAIL 0 / SKIP 6 / KNOWN_GAP 20
  reference/                Frozen reference numbers (expected_values, se3_metrics, final_metrics)
tests/                    Unit tests (python -m unittest discover -s tests)
paper/                    IEEEtran TIP manuscript skeleton (bilm_tip.tex), cover letter, refs, fig
docs/                     REVISION_MAP.md, TIP_CHECKLIST.md, REPRODUCE_TIP.md
legacy/neuro/             KBS-era code, MATLAB reference implementation and KBS LaTeX sources (read-only reference)
```

## Quick start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v          # 22 tests
python -m bilm evaluate --sequence-dir <bundle>/datasets/Town05Data_IMU_Fusion
python experiments/reproduce_kbs_numbers.py \
    --data-root  <bundle>/datasets \
    --backup-root <bundle>/baselines/_p11_backup_20261014 \
    --json experiments/reproduce_report.json
```

The frames-free reproduction bundle (235.7 MB, 1026 files) is **not** committed; it
lives on branch `repro-assets-kbs` under `neuro/kbs/repro_assets` (path at that
time: `neuro/kbs/repro_assets`). See `docs/REPRODUCE_TIP.md` for extraction commands and
the exact match/gap table.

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
| `bilm` package + 22 unit tests | done, passing |
| KBS number reproduction from bundle | 190 PASS, 0 FAIL, 6 SKIP, 20 KNOWN_GAP (see `docs/REPRODUCE_TIP.md`) |
| IEEEtran TIP skeleton (abstract 193 words, 4 pages draft) | compiles locally, no warnings |
| New TIP experiments (VPR benchmark, real VIO comparisons, multi-seed) | **pending** — see `docs/TIP_CHECKLIST.md` |

## Citation

See `CITATION.cff`. The KBS submission is cited as the source of the verified
trajectory numbers; the TIP manuscript is in preparation.