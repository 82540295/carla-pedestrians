"""Replace the agreement numbers that came from the retired label columns.

The replacements are computed from Town07_clean.csv, the only population here whose labels
and distances are both recomputed from ground truth: revisit pairs average 79.5% mean
agreement and put 48.4% of their patch pairs above 0.9, false pairs 49.0% and 2.0%. The
residual profile is restated on the same file: share above 0.9 falls 74.4, 41.5, 33.0, 17.4
percent across the 0-1, 1-2, 2-3 and 3-5 m bins.

The old profile also carried a 5-10 m bin, which the definition now excludes outright.
"""
from pathlib import Path

TEX = Path(r"D:\bilm_tip\carla-pedestrians\paper\bilm_tip.tex")
src = TEX.read_text(encoding="utf-8")

REPL = [
    # introduction, first mention
    ("(17.2\\%/11.1\\% versus 1.2--3.0\\% at cosine threshold 0.9)",
     "($48.4\\%$ of patch pairs above $0.9$ agreement for a true revisit against $2.0\\%$\n"
     "for a false candidate)"),

    # introduction, second mention
    ("At cosine\nthreshold $0.9$, true revisit edges average $17.2\\%$/$11.1\\%$ patch agreement\n"
     "versus $1.2$--$3.0\\%$ for false candidates.",
     "A true revisit puts $48.4\\%$ of its $1036$ patch pairs above $0.9$ agreement, a false\n"
     "candidate $2.0\\%$; the mean agreement is far weaker evidence on its own, $79.5\\%$\n"
     "against $49.0\\%$, because mismatched views still agree on average over half the grid."),

    # experiments, section opening
    ("true revisit edges\n"
     "average $17.2\\%$ and $11.1\\%$, whereas false candidates stay at $1.2$--$3.0\\%$.",
     "true revisit pairs put $48.4\\%$ of their patch pairs above $0.9$ agreement on average,\n"
     "false candidates $2.0\\%$; the mean agreement separates them much less, $79.5\\%$\n"
     "against $49.0\\%$, so the share and not the mean is what the gate thresholds."),

    # residual profile, and the 5-10 m sentence the definition now forbids
    ("For true edges the median agreement is\n"
     "$34.9\\%$ at residuals below $1$\\,m and $34.5\\%$ between $1$ and $2$\\,m, falls\n"
     "to $24.7\\%$ at $2$--$3$\\,m and $18.4\\%$ at $3$--$5$\\,m, and reaches $3.7\\%$\n"
     "between $5$ and $10$\\,m, where $329$ of the $806$ true edges sit. The $17.2\\%$\n"
     "and $11.1\\%$ of \\figref{fig:patch} are the near edges ($1.0$ and $4.5$\\,m),\n"
     "that is, the top of this curve rather than its bulk.",
     "For true edges the share above $0.9$ is $74.4\\%$ at residuals below $1$\\,m, $41.5\\%$\n"
     "between $1$ and $2$\\,m, $33.0\\%$ at $2$--$3$\\,m and $17.4\\%$ at $3$--$5$\\,m, while\n"
     "mean agreement over the same bins falls only from $90.0\\%$ to $67.3\\%$. The decay is\n"
     "in the share, not in the mean, and it is monotone in displacement, which is why the\n"
     "gate can be a threshold rather than a fitted score."),

    # shortlist reordering claim
    ("falls to $64.3\\%$: it is a same-viewpoint test, and inside a shortlist that",
     "reorders rather than proposes: it is a same-viewpoint test, and inside a shortlist that"),

    # contributions list
    ("Median agreement\n"
     "falls to $3.7\\%$ beyond $5$\\,m of residual, so the patch term prunes the",
     "The share above $0.9$ agreement\n"
     "falls from $74.4\\%$ below $1$\\,m to $17.4\\%$ at $3$--$5$\\,m, so the patch term prunes the"),
]

for old, new in REPL:
    n = src.count(old)
    assert n == 1, (n, old[:70])
    src = src.replace(old, new)

TEX.write_text(src, encoding="utf-8")
print("replaced", len(REPL))
for probe in ("17.2", "11.1", "34.9", "3.7\\%", "64.3"):
    print(probe, "left:", src.count(probe))