"""Cut the ablation table, which still carries the retired rows, and its reference.

The table is located by its own label and widened to the enclosing float, with an assertion
that exactly one float contains it.
"""
from pathlib import Path

TEX = Path(r"D:\bilm_tip\carla-pedestrians\paper\bilm_tip.tex")
src = TEX.read_text(encoding="utf-8")

src = src.replace("changes (Table~\\ref{tab:ablation}). Pooling", "changes. Pooling")

lines = src.splitlines(keepends=True)
idx = [i for i, l in enumerate(lines) if "\\label{tab:ablation}" in l]
assert len(idx) == 1, idx
k = idx[0]
start = max(i for i in range(k) if lines[i].startswith("\\begin{table}"))
end = min(i for i in range(k, len(lines)) if lines[i].startswith("\\end{table}"))
block = "".join(lines[start:end + 1])
assert block.count("\\begin{table}") == 1 and block.count("\\end{table}") == 1
print(f"cut lines {start + 1}-{end + 1} ({len(block.splitlines())} lines)")
del lines[start:end + 1]

src = "".join(lines)
TEX.write_text(src, encoding="utf-8")
for probe in ("0.386", "0.452", "0.354", "83.5", "tab:ablation"):
    print(probe, "left:", src.count(probe))