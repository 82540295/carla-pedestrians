"""Is the stored `cos` column even a cosine of these two frames?

Five pairs at 0.00 m apart are the same image to within a mean absolute difference of
1.7 grey levels. Any normalised-intensity cosine between them has to sit at the top of
its range. The stored column says 0.89-0.90. This recomputes a plain 32x32 cosine on the
same pairs to see whether the column can be a cosine at all, or whether it describes some
other pair of frames entirely.
"""
import csv
from pathlib import Path

import cv2
import numpy as np

F = Path(r"D:\bilm_tip\data\frames\NLM_Repro_Assets_20261128\datasets\Town07Data_IMU_Fusion")
imgs = sorted(F.glob("*.png"))  # frames sit directly in the dataset directory
rel = list(csv.DictReader(open("experiments/patch_verify/pairs/Town07_relabelled.csv",
                               newline="", encoding="utf-8")))
pos = sorted([r for r in rel if int(r["label"]) == 1], key=lambda r: float(r["dist_m"]))


def cos32(i, j):
    a = cv2.resize(cv2.imread(str(imgs[i]), 0), (32, 32)).astype(float).ravel()
    b = cv2.resize(cv2.imread(str(imgs[j]), 0), (32, 32)).astype(float).ravel()
    a -= a.mean()
    b -= b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


print("pair        dist  stored_cos  recomputed_cos32")
for r in pos[:5]:
    i, j = int(r["qi"]), int(r["cj"])
    print(f"{i:4d},{j:4d} {float(r['dist_m']):5.2f}  {float(r['cos']):9.3f}  {cos32(i, j):15.3f}")

# same for a few far pairs, to see whether the column tracks anything at all
far = [r for r in rel if int(r["label"]) == 0][:3]
for r in far:
    i, j = int(r["qi"]), int(r["cj"])
    print(f"{i:4d},{j:4d} {float(r['dist_m']):5.2f}  {float(r['cos']):9.3f}  {cos32(i, j):15.3f}  (far)")
print("stored cos: mean", f"{np.mean([float(r['cos']) for r in rel]):.3f}",
      " std", f"{np.std([float(r['cos']) for r in rel]):.3f}")