"""Delete the two inherited-label tables by line range, after checking each range.

Earlier attempt matched text and swallowed a neighbouring float. This one takes the ranges
that came from listing every \\begin{table}/\\label/\\end{table} in the file, asserts that
the expected label really sits inside the range being cut, and cuts bottom-up so the line
numbers above stay valid.

    python tools/paper/drop_tables_by_range.py
"""
from pathlib import Path

TEX = Path(r"D:\bilm_tip\carla-pedestrians\paper\bilm_tip.tex")
CUTS = [(577, 600, "tab:sgbaseline"), (526, 551, "tab:patchap")]

lines = TEX.read_text(encoding="utf-8").splitlines(keepends=True)
for start, end, label in CUTS:
    block = "".join(lines[start - 1:end])
    assert "\\begin{table}" in block, (start, "no begin")
    assert "\\end{table}" in block, (start, "no end")
    assert f"\\label{{{label}}}" in block, (start, label, "label outside range")
    print(f"cut {start}-{end} for {label}: {len(block.splitlines())} lines")

for start, end, label in CUTS:
    del lines[start - 1:end]

src = "".join(lines)
for old in ("tab:patchap", "tab:sgbaseline"):
    src = src.replace(f"\\ref{{{old}}}", "\\ref{tab:gates}")
TEX.write_text(src, encoding="utf-8")
print("done; stale refs left:", [t for t in ("tab:patchap", "tab:sgbaseline") if t in src])