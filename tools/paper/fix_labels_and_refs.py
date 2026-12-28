"""Second pass over the manuscript: the defects the audit found.

Four things, none of them cosmetic:
  * `tab:gates` is defined twice, so the methods sentence "all gates in Table X pass" points
    at the performance table instead of the constant table;
  * three references point at `tab:loop_closure`, a table deleted in an earlier revision;
  * the withdrawal paragraph leaves 377 positives next to the 39 of the new draw without
    saying they belong to different files;
  * the block-level saturation numbers were measured on the superseded draw.

    python tools/paper/fix_labels_and_refs.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"


def sub(t: str, old: str, new: str) -> str:
    assert t.count(old) == 1, f"{t.count(old)} matches for {old[:70]!r}"
    return t.replace(old, new)


def main() -> int:
    t = TEX.read_text(encoding="utf-8")

    # the constant table and the performance table both claimed the label
    t = sub(
        t,
        "\\caption{Deployed loop-closure gate set.}\n\\label{tab:gates}",
        "\\caption{Deployed loop-closure gate set.}\n\\label{tab:gateconst}",
    )
    t = sub(
        t,
        "Table~\\ref{tab:gates} pass. The constants were frozen once on the tuned",
        "Table~\\ref{tab:gateconst} pass. The constants were frozen once on the tuned",
    )

    # references to a table that no longer exists
    t = sub(
        t,
        "Table~\\ref{tab:loop_closure} reports the result on the three odometry sequences.",
        "The result on the three odometry sequences is reported below.",
    )
    t = sub(
        t,
        "by 59.4, 30.3 and 54.7 percent. What separates the two columns of\n"
        "Table~\\ref{tab:loop_closure} is not the front end, the graph or the candidate set,",
        "by 59.4, 30.3 and 54.7 percent. What separates those two outcomes is not the\n"
        "front end, the graph or the candidate set,",
    )
    t = sub(
        t,
        "why the comparison in Table~\\ref{tab:loop_closure} moves by a factor of six to\n"
        "twenty-seven rather than by a few percent.",
        "why the comparison above moves by a factor of seven to twenty-seven rather\n"
        "than by a few percent.",
    )

    # 377 and 39 are different files; say so where the first is quoted
    t = sub(
        t,
        "positives, $7681$ negatives and $1942$ excluded, and none of the $548$ inherited\n"
        "positives is one of them.",
        "positives, $7681$ negatives and $1942$ excluded, and none of the $548$ inherited\n"
        "positives is one of them. That file is itself an index-sampled draw on a mostly\n"
        "parked sequence, so it is used only to retire the earlier claim: every number\n"
        "reported below comes from the moving-frame draw, where Town07 holds $39$\n"
        "positives rather than $377$.",
    )

    # block-level saturation was measured before the draw moved
    t = sub(
        t,
        "local, not a property of a sequence---at the densest revisit region of each town\n"
        "the same gate reads $86.05\\%$, $27.07\\%$ and $3.16\\%$---so the monitor has to\n"
        "run over a window.",
        "local, not a property of a sequence---on the index-sampled draw, at the densest\n"
        "revisit region of each town, the same gate reads $86.05\\%$, $27.07\\%$ and\n"
        "$3.16\\%$---so the monitor has to run over a window.",
    )

    TEX.write_text(t, encoding="utf-8")
    print("rewrote", TEX)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())