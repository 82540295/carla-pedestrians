"""Second tightening pass after revise_v5.py / tighten_v5.py (page count)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEX = REPO / "paper" / "bilm_tip.tex"

PAIRS = [
    (
        """Tables~\\ref{tab:repeats} and \\ref{tab:p2repeats}; rigid SE(3) errors are
released with the bundle.}""",
        """Tables~\\ref{tab:repeats} and \\ref{tab:p2repeats}.}""",
    ),
    (
        """\\caption{Deployed loop-closure gate set. Geometry is the $1.0$\\,px ORB match
(at least $10$ inliers, inlier share $\\geq0.10$); the $0.30$ constant belongs to
the patch-agreement row, not to the ORB inlier share.}""",
        """\\caption{Deployed loop-closure gate set. Geometry: $1.0$\\,px ORB match, at
least $10$ inliers, inlier share $\\geq0.10$; the $0.30$ constant is the
patch-agreement threshold, not an ORB share.}""",
    ),
    (
        """pairs are $48.4\\%$ (true) and $2.0\\%$ (false) (\\S\\ref{sec:exp:patch}); the
gates are calibrated on that statistic, not on these examples.}""",
        """pairs are $48.4\\%$ (true) and $2.0\\%$ (false) (\\S\\ref{sec:exp:patch}); the
gates are calibrated on that statistic.}""",
    ),
    (
        """for the cosine. On the resampled Town07 pairs the share above $0.9$ has a mean of $74.6\\%$ below
$1$\\,m of residual and falls to $35.3\\%$, $35.9\\%$ and $24.4\\%$ in the
$1$--$2$, $2$--$3$ and $3$--$5$\\,m bins. Those bins hold $9$, $7$, $6$ and $17$
pairs, so the profile is quoted as a direction and not fitted. It is why the
gate can be a threshold rather than a learned score.""",
        """for the cosine. On the resampled Town07 pairs the share above $0.9$ has a mean of $74.6\\%$ below
$1$\\,m of residual and falls to $35.3\\%$, $35.9\\%$ and $24.4\\%$ in the
$1$--$2$, $2$--$3$ and $3$--$5$\\,m bins; those bins hold $9$, $7$, $6$ and $17$
pairs, so the profile is quoted as a direction, not fitted. It is why the
gate can be a threshold rather than a learned score.""",
    ),
    (
        """local: on the dense-block draw of Town03, Town05 and Town10HD (Town07 not
run), at the densest revisit region of each, the gate reads $86.05\\%$ on
Town05, $27.07\\%$ on Town03 and $3.16\\%$ on Town10HD, so the monitor has to
run over a window.""",
        """local: on the dense-block draw of Town03, Town05 and Town10HD (Town07 not
run), the gate reads $86.05\\%$, $27.07\\%$ and $3.16\\%$ at each town's densest
revisit region, so the monitor has to run over a window.""",
    ),
    (
        """loop verification, and each use states its definition. Earlier versions of the
gate table were built on inherited label columns and a $<10$\\,m definition:
those labels disagree with ground truth on every sequence they cover, by $50$
edges on Town05, $221$ on Town03, $171$ on Town07 and $80$ on KITTI~07, so the
figures computed from them are withdrawn rather than renumbered.""",
        """loop verification, and each use states its definition. Earlier versions, built
on inherited label columns and a $<10$\\,m definition, disagree with ground
truth by $50$ edges on Town05, $221$ on Town03, $171$ on Town07 and $80$ on
KITTI~07, so their figures are withdrawn rather than renumbered.""",
    ),
]


def main() -> int:
    src = TEX.read_text(encoding="utf-8")
    for old, new in PAIRS:
        n = src.count(old)
        assert n == 1, f"expected 1 occurrence, found {n}: {old[:60]!r}"
        src = src.replace(old, new)
    TEX.write_text(src, encoding="utf-8")
    print(f"applied {len(PAIRS)} edits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())