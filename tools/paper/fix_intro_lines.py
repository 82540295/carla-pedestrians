"""Line-indexed rewrite of the two remaining introduction sentences.

Text matching failed twice here because the wrap points are not what the grep output
suggests, so this locates the lines by the numbers they contain and replaces whole lines.
"""
from pathlib import Path

TEX = Path(r"D:\bilm_tip\carla-pedestrians\paper\bilm_tip.tex")
lines = TEX.read_text(encoding="utf-8").splitlines(keepends=True)

i349 = [i for i, l in enumerate(lines) if "34.9\\%" in l]
assert len(i349) == 1, i349
i = i349[0]
print("replacing around", i + 1, ":", lines[i].strip()[:60], "|", lines[i + 1].strip()[:60])
assert "3.7\\%" in lines[i + 1]
lines[i] = ("retrieval score: the share of its patch pairs above $0.9$ falls from\n")
lines[i + 1] = "$74.4\\%$ below $1$\\,m of residual to $17.4\\%$ at $3$--$5$\\,m, " + \
               lines[i + 1].split("$3.7\\%$ beyond $5$\\,m,", 1)[1].lstrip()

i643 = [k for k, l in enumerate(lines) if "64.3\\%" in l]
assert len(i643) == 1, i643
k = i643[0]
print("line", k + 1, ":", lines[k].strip()[:80])
lines[k] = lines[k].replace("and falls to $64.3\\%$ when patch agreement does",
                            "and falls further when the patch term reorders them")

TEX.write_text("".join(lines), encoding="utf-8")
src = "".join(lines)
for probe in ("34.9", "64.3", "3.7\\%"):
    print(probe, "left:", src.count(probe))