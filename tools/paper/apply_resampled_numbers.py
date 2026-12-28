"""Move the gate numbers onto the moving-frame population.

The four towns turned out to be 57-60% parked frames, so the numbers in the gate table and in
the patch-consistency text were averages over the same image twice. This rewrites the two
blocks that quote them, the table rows and the conclusion, and states the sampler. Every
replacement asserts on the exact source line, so a silent mismatch fails loudly.

Blocks are replaced from the bottom of the file upwards: a splice changes the line count, and
every index below refers to the file as it stands before any cut.

    python tools/paper/apply_resampled_numbers.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"


def main() -> int:
    lines = TEX.read_text(encoding="utf-8").split("\n")

    def splice(a: int, b: int, first: str, last: str, new: str) -> None:
        """Replace 1-indexed lines a..b, asserting the ends are where we think they are."""
        assert lines[a - 1].startswith(first), f"line {a}: {lines[a - 1]!r}"
        assert lines[b - 1].startswith(last), f"line {b}: {lines[b - 1]!r}"
        lines[a - 1 : b] = new.split("\n")

    # ---- table rows
    rows = {
        1435: r"Town03 & 42 & 2.38 / 100.00 & 26.92 / 83.33 \\",
        1436: r"Town05 & 35 & 2.43 / 100.00 & 35.80 / 82.86 \\",
        1437: r"Town10HD & 38 & 1.45 / 100.00 & 80.00 / 63.16 \\",
        1438: r"Town07 & 39 & 1.82 / 100.00 & 58.97 / 58.97 \\",
    }
    for ln, new in rows.items():
        assert lines[ln - 1].strip().startswith("Town"), f"line {ln}: {lines[ln - 1]!r}"
        lines[ln - 1] = new

    # ---- IV-A: regime detection numbers
    splice(
        1393, 1406,
        "The two regimes are separable without labels",
        "three is still wrong on Town03.",
        r"""The two regimes are separable without labels, by the acceptance rate of the
geometric gate itself: $0.3\%$ on KITTI~07, $51.4\%$ on Town05, $63.3\%$ on
Town03, $76.0\%$ on Town07 and $93.2\%$ on Town10HD, against precisions of
$100\%$, $2.43\%$, $2.38\%$, $1.82\%$ and $1.45\%$. A gate that accepts half the
candidates has stopped discriminating, and that is visible from its own output
rather than from a sequence name. On the three saturated towns patch agreement
then reaches $26.92\%$, $35.80\%$ and $80.00\%$ precision at $83.33\%$,
$82.86\%$ and $63.16\%$ recall. It is a refinement and never a rescue: on
Town07 it accepts no true pair the geometric gate rejects and drops $16$ that
the gate keeps, and on KITTI it costs $610$ true edges. Saturation is also
local, not a property of a sequence---at the densest revisit region of each town
the same gate reads $86.05\%$, $27.07\%$ and $3.16\%$---so the monitor has to
run over a window. Neither verifier repairs Town05, and in the saturated regime
one accepted pair in forty on Town03 is a true revisit.""",
    )

    # ---- IV-A: state the sampler, then the new precision numbers
    splice(
        1384, 1391,
        "On the corrected labels the two verifiers fail in opposite directions",
        "agreement at $0.30$ reads $80.81\\%$ precision and $63.66\\%$ recall there.",
        r"""Before the numbers, the population. $57.2\%$, $56.2\%$, $59.9\%$ and
$58.0\%$ of the frames of Town03, Town05, Town07 and Town10HD lie within
$2$\,cm of the previous frame, so a sampler that runs over frame indices spends
most of its budget on the same image twice and every average it produces
inherits the duplicates. Candidates are therefore drawn from moving frames
only: both endpoints must cover at least $1$\,m over $\pm25$ frames, with the
rest of the protocol unchanged (stride $5$, index gap $5$--$900$, $3\,000$
pairs, seed $0$), which leaves $2\,784$--$2\,819$ pairs per town.

On the corrected labels the two verifiers fail in opposite directions, which is
the result this paper can defend. On KITTI the geometric gate holds
$100.00\%$/$99.22\%$, $100.00\%$/$98.82\%$ and $96.20\%$/$93.16\%$
precision/recall on sequences 00, 05 and 06. On Town07 the gate accepts
$2\,142$ pairs of which $39$ are true, a precision of $1.82\%$: epipolar
consistency survives the repeated facades, and the false pairs carry a median
inlier share of $0.52$ (interquartile $0.45$--$0.61$) against $0.73$
($0.67$--$0.78$) for the true ones. Patch agreement at $0.30$ reads $58.97\%$
precision and $58.97\%$ recall there. The $4.45\%$ this population reported
before came from parked duplicates; with them removed Town07 sits in the same
$1.5$--$2.4\%$ band as the other three towns.""",
    )

    # ---- IV-C second stage, which used to be a table part (b) on the withdrawn population
    splice(
        510, 521,
        "Read as a second stage the term behaves as a precision filter",
        "cosine can recover them.",
        r"""Read as a second stage the term is a precision filter, and on the moving
pairs a sharp one. Town07's geometric gate accepts $2\,142$ pairs at $1.82\%$
precision; requiring an agreement of $0.15$ cuts that to $81$ pairs at $44.4\%$
precision and $92.3\%$ recall, $0.20$ gives $91.2\%$ at $79.5\%$, and the
deployed $0.30$ gives $23$ pairs, all of them true, at $58.97\%$ recall. The
price is recall, and it is paid at the operating point: each of the four towns
loses between $6$ and $16$ true pairs to the $0.30$ threshold and gains none. On
KITTI the same threshold cannot be raised, because there the inlier share of a
true pair sits below $0.30$---recall falls to $68.6\%$, $47.6\%$ and $47.4\%$ at
$0.30$ and to $3.75\%$ at $0.60$ on sequences 00, 05 and 06---so the $0.10$
constant is what keeps recall at $99\%$, and the scale of the statistic is
front-end dependent, as \S\ref{sec:exp:transfer} reports for the cosine.""",
    )

    # ---- IV-C residual profile
    splice(
        501, 508,
        r"Table~\ref{tab:gates} gives average precision",
        "gate can be a threshold rather than a fitted score.",
        r"""As a ranking score the patch term is not a better retrieval score; it is a
same-viewpoint test. On the resampled Town07 pairs the share above $0.9$ has a
mean of $74.6\%$ below $1$\,m of residual and $35.3\%$, $35.9\%$ and $24.4\%$ in
the $1$--$2$, $2$--$3$ and $3$--$5$\,m bins, and no true pair beyond $1$\,m puts
a quarter of its patches above $0.9$. Those bins hold $9$, $7$, $6$ and $17$
pairs, so the profile is quoted as a direction and not fitted. It is why the
gate can be a threshold rather than a learned score.""",
    )

    # ---- IV-C population paragraph: the 10 m population is gone, say what replaced it
    splice(
        488, 499,
        "Five edges cannot say how often the statistic fires",
        "the deployed conjunction sees.",
        r"""Five edges cannot say how often the statistic fires, so the same statistic is
scored over the candidate populations of the four towns, built as in
\S\ref{sec:exp:loop}: frames sampled every five, resized to $518\times392$ and
re-encoded with the frozen DINOv2-S encoder, which reproduces the shipped
embeddings to a cosine of $1.00000$, with candidates drawn only from frames that
are moving, because $57$--$60\%$ of the frames in these sequences sit within
$2$\,cm of the previous one. The four populations hold $11\,213$ pairs with
$154$ true edges (Town03 $42$, Town05 $35$, Town07 $39$, Town10HD $38$), a true
edge being a pair within $5$\,m and $60^\circ$ with the $5$--$20$\,m band
excluded. The streak gate cannot be evaluated on strided frames, so the
population is a superset of what the deployed conjunction sees.""",
    )

    text = "\n".join(lines)

    old_cap = "Cells are\nprecision / recall in percent;"
    assert text.count(old_cap) == 1
    text = text.replace(
        old_cap,
        "Candidates for the towns come from moving frames only "
        "(\\S\\ref{sec:exp:abl}), and the true-edge column counts the positives in\n"
        "each population. Cells are precision / recall in percent;",
    )

    old_c1 = "On the $32\\,210$\ncandidate pairs assembled here the agreement score is a usable second stage"
    assert text.count(old_c1) == 1
    text = text.replace(
        old_c1,
        "On the $11\\,213$ town pairs assembled here the agreement score is a\n"
        "usable second stage",
    )

    old_c2 = "$80.81\\%$ precision at $63.66\\%$ recall on\nthe relabelled Town07 population"
    assert text.count(old_c2) == 1
    text = text.replace(
        old_c2,
        "$58.97\\%$ precision at $58.97\\%$ recall on\nthe relabelled Town07 population",
    )

    TEX.write_text(text, encoding="utf-8")
    print("rewrote", TEX)
    for bad in ("80.81", "63.66", "4.45", "32\\,210", "2.89", "2.78", "2.50"):
        print(f"  remaining {bad!r}: {text.count(bad)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())