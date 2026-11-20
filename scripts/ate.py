#!/usr/bin/env python3
"""ATE RMSE of a run's latest best__*.tum against EuRoC ground truth (rigid SE(3) fit).
usage: ate.py RESULT_FOLDER GT  (GT: EuRoC mav0/state_groundtruth_estimate0/data.csv or a TUM file)"""
import numpy as np, sys, glob, re, csv
res, gtf = sys.argv[1], sys.argv[2]
best = max(glob.glob(res + '/best__*.tum'), key=lambda f: int(re.search(r'best__(\d+)', f).group(1)))
est = np.loadtxt(best)
if gtf.endswith('.csv'):
    gt = np.loadtxt(gtf, delimiter=',', comments='#')[:, :4]
    gt[:, 0] *= 1e-9
else:
    gt = np.loadtxt(gtf)
idx = np.searchsorted(gt[:, 0], est[:, 0]).clip(1, len(gt) - 1)
idx = np.where(np.abs(gt[idx - 1, 0] - est[:, 0]) < np.abs(gt[idx, 0] - est[:, 0]), idx - 1, idx)
ok = np.abs(gt[idx, 0] - est[:, 0]) < 0.02
P, Q = est[ok, 1:4], gt[idx[ok], 1:4]
mp, mq = P.mean(0), Q.mean(0)
U, _, Vt = np.linalg.svd((Q - mq).T @ (P - mp))
R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
err = np.linalg.norm((R @ (P - mp).T).T + mq - Q, axis=1)
rows = list(csv.DictReader(open(res + '/trace.csv')))
print(f"ate_rmse={np.sqrt((err**2).mean()) * 1e3:.1f}mm matched={ok.sum()} cover={rows[-1]['best_DA_max_detection_time']} "
      f"iterations={int(rows[-1]['iteration']) + 1} wall_s={float(rows[-1]['wall_s']):.0f}")
