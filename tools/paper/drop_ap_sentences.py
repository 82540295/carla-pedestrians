"""Remove the sentences that quoted the deleted tables, without touching anything else.

Each replacement is asserted to occur exactly once, so a silent miss cannot leave a dangling
number behind and pass for success.
"""
from pathlib import Path

TEX = Path(r"D:\bilm_tip\carla-pedestrians\paper\bilm_tip.tex")
src = TEX.read_text(encoding="utf-8")

REPL = [
    ("term is better on none of the three sequences that have true edges: $0.909$\n"
     "against $0.837$ on Town07, where the descriptor already succeeds, $0.241$\n"
     "against $0.217$ on KITTI~07, and $0.008$ for both on Town05, where the true\n"
     "revisit never enters the shortlist; the mean over the three is $0.354$ against\n"
     "$0.386$. The term is not a better",
     "term is not a better"),

    ("Pooling is not neutral: max-pooling the\n"
     "same patch grid raises mean average precision from $0.386$ to $0.452$ and the\n"
     "middle facade band leaves it at $0.390$, while the patch term over the same\n"
     "pairs gives $0.354$. The deployed descriptor is mean-pooled because it is the",
     "Pooling is not neutral, and the ablation that would quantify it is deliberately\n"
     "not reported: it was measured against label columns that do not survive the\n"
     "relabelling, so a comparison of pooling rules on those rows would inherit the\n"
     "error. The deployed descriptor is mean-pooled because it is the"),

    ("rather than a better retrieval score---macro AP $0.354$ against the descriptor's\n"
     "$0.386$, and $28.5\\%\\rightarrow48.7\\%$ precision at $93.1\\%$ recall on Town07 at\n"
     "the deployed operating point---",
     "rather than a better retrieval score---$80.81\\%$ precision at $63.66\\%$ recall on\n"
     "the relabelled Town07 population, at the operating point where the geometric gate\n"
     "has saturated---"),
]

for old, new in REPL:
    n = src.count(old)
    assert n == 1, (n, old[:60])
    src = src.replace(old, new)

TEX.write_text(src, encoding="utf-8")
print("replaced", len(REPL))
for probe in ("0.386", "0.452", "0.354"):
    print(probe, "occurrences left:", src.count(probe))