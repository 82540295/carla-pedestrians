"""Every number printed in the manuscript must exist in some results file.

Not a semantic check: it cannot know whether a number is used in the right
sentence. What it catches is the cheap, fatal class of error --- a digit typed by
hand from a table that said something else --- by asking a single question of
each decimal in the .tex: is this value (at this precision) present anywhere
under experiments/?

Percentages are matched against both the raw value and 100x the raw value, since
a JSON stores 0.657 where the paper prints 65.7\%.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEX = REPO / "paper" / "bilm_tip.tex"
RESULTS = REPO / "experiments"

SKIP_RANGE = re.compile(r"\\(ref|eqref|cite|label|includegraphics|begin|end)\{[^}]*\}")
NUM = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w.])")


def collect(path: Path, out: set, depth: int = 0):
    if depth > 12:
        return
    if isinstance(path, dict):
        for v in path.values():
            collect(v, out, depth + 1)
    elif isinstance(path, list):
        for v in path:
            collect(v, out, depth + 1)
    elif isinstance(path, (int, float)) and not isinstance(path, bool):
        out.add(float(path))


def main():
    values: set = set()
    for f in RESULTS.rglob("*.json"):
        try:
            collect(json.loads(f.read_text(encoding="utf-8")), values)
        except Exception:
            continue
    print(f"numbers in results: {len(values)}")

    text = TEX.read_text(encoding="utf-8")
    text = SKIP_RANGE.sub(" ", text)
    seen = []
    for m in NUM.finditer(text):
        tok = m.group(1)
        dec = len(tok.split(".")[1])
        v = float(tok)
        seen.append((tok, dec, v))

    missing = []
    for tok, dec, v in seen:
        tol = 0.51 * 10 ** (-dec)
        if any(abs(v - x) <= tol for x in values):
            continue
        if any(abs(v / 100.0 - x) <= 0.51 * 10 ** (-(dec + 2)) for x in values):
            continue
        missing.append((tok, dec))

    uniq = sorted(set(missing), key=lambda t: -int(t[0].replace(".", "")))
    print(f"decimals printed in tex: {len(seen)}  distinct: {len(set(t[0] for t in seen))}")
    print(f"not found in results: {len(uniq)}")
    for tok, _ in uniq[:60]:
        print("  ", tok)


if __name__ == "__main__":
    main()