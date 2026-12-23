"""误差是否每次都重复：各次之间按路径位置对齐后的相关系数（只看画线部分）。"""

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from paths import record
import numpy as np
from arm import RAD
from so101_house.kinematics import Kinematics

k = Kinematics(0.0)
F = {
    "1 P16 old": "run1_p16",
    "2 P32 old": "run2_p32",
    "3 P32 new": "run3_p32_newcal",
    "4 near": "run4_p32_newcal_near",
}
E, J, N = {}, {}, None
for n, f in F.items():
    L = np.load(record(f"{f}.npz"))
    d = L["phase"] == "draw"
    q = L["q_meas"][d]
    E[n] = (np.array([k.pose(a)[0] for a in q]) - L["p_des"][d]) * 1000
    J[n] = (q - L["q_ref"][d]) / RAD


def lp(x, w):
    if w <= 1:
        return x
    h = np.hanning(w + 2)[1:-1]
    h /= h.sum()
    return np.column_stack([np.convolve(c, h, "same") for c in x.T])


def cc(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())


K = list(F)
for w in (1, 25, 75):
    print(f"平滑 {w * 0.02:.2f} s")
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = lp(E[K[i]], w), lp(E[K[j]], w)
            s = cc(a, b)
            sh = [cc(a, np.roll(b, r, 0)) for r in range(250, len(b) - 250, 50)]
            r = lambda v: np.sqrt((v**2).sum(1).mean())
            g = np.sum(a * b) / np.sum(b * b)
            print(
                f"  {K[i]:10s} vs {K[j]:10s} 误差相关 {s:+.2f}（随机错位 ±{2 * np.std(sh):.2f}）  用后者预测前者能消掉 RMS 的 {100 * (1 - r(a - max(g, 0) * b) / r(a)):.0f}%  各关节",
                [
                    round(float(cc(lp(J[K[i]][:, c : c + 1], w), lp(J[K[j]][:, c : c + 1], w))), 2)
                    for c in range(5)
                ],
            )
