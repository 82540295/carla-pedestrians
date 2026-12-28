"""Same correction at the two remaining mentions in the introduction."""
from pathlib import Path

TEX = Path(r"D:\bilm_tip\carla-pedestrians\paper\bilm_tip.tex")
src = TEX.read_text(encoding="utf-8")

REPL = [
    ("its median agreement falls from $34.9\\%$ below $1$\\,m\n"
     "residual to $3.7\\%$ beyond $5$\\,m,",
     "the share of its patch pairs above $0.9$ falls from $74.4\\%$ below $1$\\,m\n"
     "of residual to $17.4\\%$ at $3$--$5$\\,m,"),
    ("it lifts precision on Town07 from $28.5\\%$ to $48.7\\%$ while",
     "it holds $80.81\\%$ precision at $63.66\\%$ recall on Town07 at the saturated\n"
     "operating point while"),
    ("and falls to $64.3\\%$ when patch agreement does",
     "and falls further when the patch term is used to reorder them"),
]

for old, new in REPL:
    n = src.count(old)
    assert n == 1, (n, old[:60])
    src = src.replace(old, new)

TEX.write_text(src, encoding="utf-8")
for probe in ("34.9", "64.3", "28.5", "48.7"):
    print(probe, "left:", src.count(probe))