"""同一组关节指令，在各种解释下夹爪尖的实际位置差多少。"""

import numpy as np, arm
from paths import record
from zero_fit import load_fit
from so101_house.kinematics import Kinematics

f = load_fit()
k = Kinematics(0.0)
L = np.load(record("run1_p16.npz"))
d = np.flatnonzero(L["phase"] == "draw")[::40]
Q = L["q_ref"][d]
A = np.array([k.pose(q)[0] for q in Q]) * 1000
for n, (o, t, h) in f["candidates"].items():
    B = np.array([k.pose(q - f["offset"] + o)[0] for q in Q]) * 1000
    B[:, 2] += B[:, 0] * t + h * 1000
    e = B - A
    s = np.ptp(B[:, 0]) / np.ptp(A[:, 0])
    print(
        f"{n:18s} dx {e[:, 0].min():+.1f}..{e[:, 0].max():+.1f}  dy {np.abs(e[:, 1]).max():.1f}  dz {e[:, 2].min():+.1f}..{e[:, 2].max():+.1f} mm  x-scale {s:.3f}"
    )
