"""延迟补偿比较：用实测延迟和速度上限的模型。python comp.py dyn|qs [near|standard] [elbow倍数]"""

import os

[
    os.environ.setdefault(*x)
    for x in (("LAT", "0.01"), ("CAP", "521"), ("FIT", "fit_measured.json"))
]  # 实测值：总延迟约 10 ms，速度上限 521 刻度/秒
import sys
from gain import safe
from screen import *

S = 0.012
V = {
    "现在": {},
    "目标提前10ms": dict(ahead=0.01),
    "目标提前20ms": dict(ahead=0.02),
    "目标提前40ms": dict(ahead=0.04),
    "比例.5": dict(kp=0.5, slew=S),
    "比例.75": dict(kp=0.75, slew=S),
    "比例1": dict(kp=1, slew=S),
    "比例.75+提前20ms": dict(kp=0.75, slew=S, ahead=0.02),
    "比例.75+预测10ms": dict(kp=0.75, slew=S, pred=0.01),
    "比例1+预测10ms": dict(kp=1, slew=S, pred=0.01),
}
if __name__ == "__main__":
    t, place, el = (
        sys.argv[1],
        (sys.argv + ["near"])[2] if len(sys.argv) > 2 else "near",
        float(sys.argv[3]) if len(sys.argv) > 3 else 1.0,
    )
    C = [
        dict(c, elbow=el, **({"dyn": 1} if t == "dyn" else {}))
        for c in conds(16, 3000 + 100 * (t == "dyn"), 0.2, 0.2)
    ]
    J = [(o, place, 2, c) for o in V.values() for c in C]
    with ProcessPoolExecutor(7) as ex:
        R = list(ex.map(safe, J, chunksize=2))
    N = len(C)
    b = R[:N]
    print(
        f"== {t} {place} 延迟 {os.environ.get('LAT')} s 速度上限 {os.environ.get('CAP')} 肘部摩擦 x{el}"
    )
    for i, v in enumerate(V):
        r = R[i * N : (i + 1) * N]
        ok = [x for x in r if x]
        m = lambda k: f"{k} {np.mean([x[k] for x in ok]):.2f}±{np.std([x[k] for x in ok]):.2f}"
        dl = [100 * (x["con"] / y["con"] - 1) for x, y in zip(r, b) if x and y]
        print(
            f"{v:14s}",
            *(m(k) for k in ("rms", "con", "cmax", "jag", "eff", "cmdv")),
            "摆动",
            max(x["swings"] for x in ok),
            "停机",
            N - len(ok),
            f"轮廓变化 {np.mean(dl):+.0f}% 较好 {sum(a < 0 for a in dl)}/{N}",
        )
