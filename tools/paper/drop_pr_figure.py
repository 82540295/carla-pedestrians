"""Retire the PR figure that was drawn from the withdrawn labels.

The curve cannot be corrected cell by cell any more than the tables could, and the claim it
illustrated (patch as a second-stage ranker) is no longer made. The float goes; references to
it are retargeted so no dangling pointer survives.
"""
from pathlib import Path

TEX = Path(r"D:\bilm_tip\carla-pedestrians\paper\bilm_tip.tex")
src = TEX.read_text(encoding="utf-8")

lines = src.splitlines(keepends=True)
idx = [i for i, l in enumerate(lines) if "\\label{fig:patchpr}" in l]
assert len(idx) == 1, idx
k = idx[0]
start = max(i for i in range(k) if lines[i].startswith("\\begin{figure}"))
end = min(i for i in range(k, len(lines)) if lines[i].startswith("\\end{figure}"))
block = "".join(lines[start:end + 1])
assert block.count("\\begin{figure}") == 1 and block.count("\\end{figure}") == 1
print(f"cut figure at {start + 1}-{end + 1} ({len(block.splitlines())} lines)")
del lines[start:end + 1]

src = "".join(lines)
src = src.replace("\\figref{fig:patchpr}(a)", "Table~\\ref{tab:gates}")
src = src.replace("\\figref{fig:patchpr}", "Table~\\ref{tab:gates}")
TEX.write_text(src, encoding="utf-8")
print("fig:patchpr left:", src.count("fig:patchpr"),
      "| fig_pr_patch left:", src.count("fig_pr_patch"))