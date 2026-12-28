import csv
from pathlib import Path

import cv2
import numpy as np

F = Path(r"D:\bilm_tip\data\frames\NLM_Repro_Assets_20261128\datasets\Town07Data_IMU_Fusion")
sub = F / "images"
imgs = sorted(sub.glob("*.png")) if sub.exists() else sorted(F.glob("*.png"))
print("frame files", len(imgs), imgs[0].name, imgs[-1].name)

rel = list(csv.DictReader(open("experiments/patch_verify/pairs/Town07_relabelled.csv",
                               newline="", encoding="utf-8")))
pos = sorted([r for r in rel if int(r["label"]) == 1], key=lambda r: float(r["dist_m"]))
for r in pos[:5]:
    i, j = int(r["qi"]), int(r["cj"])
    a = cv2.imread(str(imgs[i]), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(imgs[j]), cv2.IMREAD_GRAYSCALE)
    a2, b2 = cv2.resize(a, (160, 120)), cv2.resize(b, (160, 120))
    corr = np.corrcoef(a2.ravel().astype(float), b2.ravel().astype(float))[0, 1]
    diff = np.abs(a2.astype(int) - b2.astype(int)).mean()
    print(f"{i:4d},{j:4d} dist {float(r['dist_m']):5.2f} cos {float(r['cos']):.3f} "
          f"frac {float(r['frac090']):.3f} pixcorr {corr:.3f} meanabs {diff:.1f}")

for k in (0, 50, 200):
    a = cv2.resize(cv2.imread(str(imgs[k]), 0), (160, 120))
    b = cv2.resize(cv2.imread(str(imgs[k + 1]), 0), (160, 120))
    print(f"adjacent {k}->{k+1} pixcorr "
          f"{np.corrcoef(a.ravel().astype(float), b.ravel().astype(float))[0, 1]:.3f}")