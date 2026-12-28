"""The last three places that still quote the index-sampled population.

Rewriting the gate table left the introduction, the restriction list and the cross-front-end
paragraph quoting numbers from the withdrawn 10 000-pair draw. Two of them are replaced by
the moving-frame values; the cross-front-end one cannot be recomputed without re-mining the
shortlists for three retrievers, so it is kept and labelled as what it is.

    python tools/paper/apply_resampled_intro.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"


def sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"{text.count(old)} matches for {old[:60]!r}"
    return text.replace(old, new)


def main() -> int:
    t = TEX.read_text(encoding="utf-8")

    t = sub(
        t,
        "Scored over $32\\,210$ candidate\n"
        "pairs the statistic turns out to be a same-viewpoint test rather than a\n"
        "retrieval score: the share of its patch pairs above $0.9$ falls from\n"
        "$74.4\\%$ below $1$\\,m of residual to $17.4\\%$ at $3$--$5$\\,m, and as a second stage at the deployed\n"
        "cosine gate it lifts precision on Town07 from $28.5\\%$ to $48.7\\%$ while\n"
        "keeping $93.1\\%$ of the true edges.",
        "Scored over $11\\,213$ town candidate\n"
        "pairs drawn from moving frames the statistic turns out to be a same-viewpoint\n"
        "test rather than a retrieval score: the share of its patch pairs above $0.9$\n"
        "falls from $74.6\\%$ below $1$\\,m of residual to $24.4\\%$ at $3$--$5$\\,m, and\n"
        "applied to the $2\\,142$ pairs the geometric gate accepts on Town07 it leaves\n"
        "$23$, at $58.97\\%$ recall, every one of them a true revisit.",
    )

    t = sub(
        t,
        "On $32\\,210$\ncandidate pairs shared with SuperPoint--SuperGlue",
        "On the candidate pairs shared with SuperPoint--SuperGlue",
    )

    t = sub(
        t,
        "falls from $74.4\\%$ below $1$\\,m to $17.4\\%$ at $3$--$5$\\,m, so the patch term prunes the",
        "falls from $74.6\\%$ below $1$\\,m to $24.4\\%$ at $3$--$5$\\,m on the Town07\n"
        "moving-frame pairs, so the patch term prunes the",
    )

    t = sub(
        t,
        "The DINOv2-S rows\n"
        "reproduce Table~\\ref{tab:gates} exactly at the deployed threshold\n"
        "($28.5\\%$ precision at $96.5\\%$ recall on Town07), so the label set is the one\n"
        "of that table; the other two shortlists cover $561$ and $780$ of Town07's\n"
        "positives, which is why the rows are not divided by the same number.",
        "The DINOv2-S rows\n"
        "reproduce the deployed threshold on Town07 at $28.5\\%$ precision and $96.5\\%$\n"
        "recall, and all three retrievers are scored on the same $10\\,000$ index-sampled\n"
        "pairs, the draw used before the candidate set moved to moving frames in\n"
        "\\S\\ref{sec:exp:abl}: the comparison is internally consistent, but its precision\n"
        "column is not comparable with Table~\\ref{tab:gates}. The other two shortlists\n"
        "cover $561$ and $780$ of Town07's positives, which is why the rows are not\n"
        "divided by the same number.",
    )

    TEX.write_text(t, encoding="utf-8")
    print("rewrote", TEX)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())