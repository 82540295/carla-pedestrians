import csv
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\bilm_tip\data\frames\NLM_Repro_Assets_20261128\datasets")
PAIRS = Path(r"D:\bilm_tip\carla-pedestrians\experiments\patch_verify\pairs")
MAP = {"Town05": "Town05Data_IMU_Fusion", "Town03": "Town03Data_IMU_Fusion",
       "Town07": "Town07Data_IMU_Fusion", "KITTI07": "KITTI07Data_IMU_Fusion",
       "KITTI09": "KITTI09Data_IMU_Fusion"}
NEAR, FAR, YAW = 5.0, 20.0, 60.0

for name, d in MAP.items():
    f = PAIRS / f"{name}.csv"
    if not f.exists():
        print(name, "no pair file")
        continue
    gt = np.genfromtxt(ROOT / d / "ground_truth.txt", delimiter=",", names=True)
    xyz = np.stack([gt["pos_x"], gt["pos_y"], gt["pos_z"]], 1)
    yaw = gt["yaw"].astype(float)
    rows = list(csv.DictReader(f.open(newline="", encoding="utf-8")))
    pos = neg = exc = 0
    old = 0
    for r in rows:
        i, j = int(float(r["qi"])), int(float(r["cj"]))
        if i >= len(xyz) or j >= len(xyz):
            continue
        dd = float(np.linalg.norm(xyz[i] - xyz[j]))
        dy = abs(np.degrees(np.arctan2(np.sin(yaw[j] - yaw[i]), np.cos(yaw[j] - yaw[i]))))
        if dd < NEAR and dy < YAW:
            pos += 1
        elif dd > FAR:
            neg += 1
        else:
            exc += 1
        old += int(float(r["label"]) == 1)
    print(f"{name:8s} rows {len(rows):5d} pos {pos:4d} neg {neg:5d} exc {exc:4d} "
          f"| labels say pos {old:4d}")