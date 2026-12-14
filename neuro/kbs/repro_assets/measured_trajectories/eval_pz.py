"""Evaluate an OpenVINS poseimu file (space separated, y flipped) against a TUM ground truth.

usage: python eval_pz.py <pz> <gt_tum> <out_json>
Mirrors eval_ov_full2.py but takes the paths on the command line.
"""
import json
import sys

import numpy as np

pz, gt_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]

ov = np.loadtxt(pz, comments='#')
gt = np.loadtxt(gt_path)
t = ov[:, 0]
p = ov[:, 1:4].copy()
p[:, 1] *= -1
g = np.column_stack([np.interp(t, gt[:, 0], gt[:, i]) for i in range(1, 4)])


def um(X, Y, sc=True):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    C = Yc.T @ Xc / len(X)
    U, S, Vt = np.linalg.svd(C)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    var = (Xc ** 2).sum() / len(X)
    s = (S.sum() / var) if sc else 1.0
    return s, R, my - s * R @ mx


res = {}
for name, sc in (('sim3', True), ('se3', False)):
    s, R, tt = um(p, g, sc)
    pa = (s * (R @ p.T)).T + tt
    e = np.linalg.norm(pa - g, axis=1)
    L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
    res[name] = {
        'scale': float(s),
        'ate_rmse_m': float(np.sqrt((e ** 2).mean())),
        'ate_mean_m': float(e.mean()),
        'ate_max_m': float(e.max()),
        'ate_p95_m': float(np.percentile(e, 95)),
        'ate_over_length_pct': float(100 * np.sqrt((e ** 2).mean()) / L),
        'terminal_error_m': float(e[-1]),
        'terminal_drift_pct': float(100 * e[-1] / L),
    }

L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
Lp = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
out = {
    'method': 'OpenVINS 2.7 (mono-inertial, cam0+IMU)',
    'poses': int(len(t)),
    't_start_s': float(t[0]),
    't_end_s': float(t[-1]),
    'coverage_s': float(t[-1] - t[0]),
    'gt_length_m': float(L),
    'traj_length_m': float(Lp),
    **res,
}
open(out_path, 'w', encoding='utf-8').write(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps(out, indent=2, ensure_ascii=False))
