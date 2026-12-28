"""Drop the two tables built on inherited labels, and retarget the refs.

The labels behind them are wrong on every sequence and use a <10 m definition, so the rows
cannot be corrected one cell at a time. Removing the tables and pointing every reference at
the spec-label summary is the only version where no stale number survives.

    python tools/paper/drop_stale_tables.py
"""
import re
from pathlib import Path

TEX = Path(r"D:\bilm_tip\carla-pedestrians\paper\bilm_tip.tex")
DROP = ("tab:patchap", "tab:superglue")
src = TEX.read_text(encoding="utf-8")

removed = []
for label in DROP:
    m = re.search(r"\\begin\{table\}\[t\][\s\S]*?\\label\{" + re.escape(label) + r"\}[\s\S]*?\\end\{table\}\n?", src)
    if not m:
        print("not found:", label)
        continue
    block = m.group(0)
    start = src.rfind("\\begin{table}", 0, m.end())
    # widen to the real beginning of the float that carries this label
    b = src.find("\\begin{table}", m.start() - 1)
    end = src.find("\\end{table}", m.start()) + len("\\end{table}\n")
    src = src[:b] + src[end:]
    removed.append(label)

src = src.replace("Table~\\ref{tab:patchap}", "Table~\\ref{tab:gates}")
src = src.replace("\\ref{tab:patchap}", "\\ref{tab:gates}")
src = src.replace("\\ref{tab:superglue}", "\\ref{tab:gates}")
TEX.write_text(src, encoding="utf-8")
print("removed", removed)
print("remaining refs to dropped labels:",
      [l for l in DROP if l in src])