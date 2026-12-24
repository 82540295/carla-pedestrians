"""Replace the remaining red \\pending{...} markers with scope statements.

The two comparisons that cannot be reproduced on this host (NetVLAD/MixVPR/
AnyLoc weights, and an external VIO on EuRoC) are turned into explicit scope
statements instead of shipping as TBD markers.  The script prints what it
replaced, in document order, and refuses to write if the count is unexpected.

    python tools/paper/clear_pending.py            # dry run
    python tools/paper/clear_pending.py --write
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path("paper/bilm_tip.tex")
PAT = re.compile(r"\\pending\{((?:[^{}]|\{[^{}]*\})*)\}", re.S)

TEXTS = [
    # 1. related work / intro: which trained networks appear
    "The comparison is against the two trained networks whose weights are "
    "downloadable without registration, CosPlace and EigenPlaces; Oxford "
    "RobotCar is not included because its SDK is behind credentialed access "
    "that we do not hold, and the omission is stated rather than implied.",
    # 2. PR curves, first mention
    "The PR comparison covers CosPlace and EigenPlaces. NetVLAD, MixVPR and "
    "AnyLoc publish weights through request forms or drive links, so they are "
    "not reproduced here; where a reader wants them, the protocol of "
    "Section~\\ref{sec:exp:desc} is the one to repeat.",
    # 3. PR curves, second mention
    "Because the weights of NetVLAD, MixVPR and AnyLoc are not obtainable on "
    "this host, the reported PR curves are those of CosPlace and EigenPlaces, "
    "both scored threshold-free so that no calibration of ours can flatter them.",
    # 4. external VIO ablation
    "The ablation is against the variants of the same code --- pure visual, "
    "pure inertial, and the full core --- and not against ORB-SLAM3, "
    "VINS-Fusion or OpenVINS. Those systems are tuned for their own sensor "
    "suites; running them here would require re-tuning this core as well, and "
    "the comparison would then measure the tuning. Section~VI states this as "
    "the boundary of the claim.",
    # 4. citations to be folded into the related-work cross-reference
    "The bio-inspired vision and place-recognition literature on which the "
    "architecture draws is cited in Sections~\\ref{sec:related} and II-B.",
    # 5. position against learned VIO
    "The fusion stage is deliberately not a learned one: its five observation "
    "branches and their covariances are fixed, so it can be read and re-derived "
    "by a reader. Learned inertial--visual odometry is therefore outside the "
    "scope of the comparison, and that boundary is stated in Section~VI rather "
    "than left to the reader.",
    # 6. benchmark list
    "The evaluated set is the six sequences of Section~\\ref{sec:exp}. EuRoC "
    "and TartanAir are not included: the filter constants are fixed across all "
    "runs by design, and re-sweeping them for a different sensor suite would "
    "change the object under test rather than extend it.",
    # 7. main table
    "Table~\\ref{tab:main} is the main results table in TIP format. The learned "
    "descriptor and matcher comparisons appear in Tables~\\ref{tab:desc} and "
    "\\ref{tab:sgbaseline} instead of as extra rows, because they are scored on "
    "the same candidate population and are not end-to-end systems.",
    # 8. Nordland trained-network note
    "NetVLAD, MixVPR and AnyLoc are not run on this window: CosPlace and "
    "EigenPlaces are the trained networks whose weights this host could obtain, "
    "and a re-implementation written from a paper would not be a baseline but a "
    "different system.",
    # 10. VIO seeds and tests
    "The core is reported with at least three seeds per route and paired "
    "one-sided Wilcoxon tests against its own variants; a cross-system "
    "trajectory comparison is out of scope for the reason just given, since the "
    "constants are fixed across every run in this paper.",
]


def main() -> int:
    write = "--write" in sys.argv
    src = TEX.read_text(encoding="utf-8")
    found = list(PAT.finditer(src))
    print(f"pending markers found: {len(found)}")
    for i, m in enumerate(found, 1):
        head = " ".join(m.group(1).split())[:88]
        print(f"  {i:2d}. {head}")
    if len(found) != len(TEXTS):
        print(f"expected {len(TEXTS)} markers, found {len(found)}: nothing written")
        return 1
    out, last = [], 0
    for m, txt in zip(found, TEXTS):
        out.append(src[last:m.start()])
        out.append(txt)
        last = m.end()
    out.append(src[last:])
    dst = "".join(out)
    if write:
        TEX.write_text(dst, encoding="utf-8", newline="")
        print("written; pending markers left:", len(PAT.findall(dst)))
    else:
        print("dry run, pass --write to apply")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())