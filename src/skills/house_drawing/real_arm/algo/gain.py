"""修正强度和延迟：摩擦参数按同样的延迟重新拟合过。FIT=fit_lagN.json python gain.py N dyn|qs"""

import sys
import screen
from screen import *


def safe(j):
    try:
        return simulate(j)
    except SafetyStop:
        return None


V = {
    "现在": {},
    **{f"比例{k}": dict(kp=k, slew=0.012) for k in (0.25, 0.5, 0.75, 1)},
    "前馈1": dict(ff=1),
    "比例.25+前馈1": dict(kp=0.25, ff=1, slew=0.012),
    "比例.5+前馈1": dict(kp=0.5, ff=1, slew=0.012),
}
if __name__ == "__main__":
    n, t = int(sys.argv[1]), sys.argv[2]
    C = [
        dict(c, delay=n, **({"dyn": 1} if t == "dyn" else {}))
        for c in conds(14, 1000 + 100 * (t == "dyn"), 0.2, 0.2)
    ]
    J = [(o, "near", 2, c) for o in V.values() for c in C]
    with ProcessPoolExecutor(9) as ex:
        R = list(ex.map(safe, J, chunksize=2))
    print(f"== 延迟 {n * 20} ms {t}")
    N = len(C)
    b = R[:N]
    for i, v in enumerate(V):
        r = R[i * N : (i + 1) * N]
        ok = [x for x in r if x]
        m = lambda k: f"{k} {np.mean([x[k] for x in ok]):.2f}±{np.std([x[k] for x in ok]):.2f} "
        w = [sum(bool(x and y) and x[k] < y[k] for x, y in zip(r, b)) for k in ("rms", "jag")]
        print(
            f"{v:14s}",
            *(m(k) for k in ("rms", "max", "con", "jag", "eff", "effr", "cmdv")),
            "最多摆动",
            max(x["swings"] for x in ok),
            "失控停机",
            N - len(ok),
            f"较好 rms/锯齿 {w[0]}/{w[1]} of {N}",
        )
