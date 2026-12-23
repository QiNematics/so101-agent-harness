"""比较零位偏差的几种解释。事先定好的规则：
评分 = 每次留出 2 点（21 种组合）的预测 RMS；独立测试 = 7 点全拟合后预测旧标定的 5 点（换算到新零位）。
关节类参数带 3° 的弱先验（和第一次相同），其余无先验。只计算。"""

import itertools, json
from pathlib import Path
import numpy as np
from geometry import Geometry
from paths import NEW_CAL as NEW, OLD_CAL

T0 = -2.4
G = Geometry(0.0)
D = np.radians(1)


def load():
    n = json.loads(next(NEW.glob("touch_check_*.json")).read_text(encoding="utf-8"))
    o = json.loads((OLD_CAL / "hand_check_old_calibration.json").read_text(encoding="utf-8"))[
        "touch"
    ]
    s = np.radians([*json.loads((NEW / "zero_shift_deg.json").read_text()).values()][:5])
    return [(np.array(t["q"]), t["grip"]) for t in n], [
        (np.array(t["q"]) - s, t["grip"]) for t in o
    ]


def tip(pt, off):
    return G.lowest(pt[0] + off, pt[1], only=("gripper", "moving_jaw_so101_v1")) * 1000


def height(pt, m, x):
    """参数单位：关节为度，长度为 mm，倾斜为度。返回相对桌面的高度。"""
    off = np.zeros(5)
    extra = 0
    k = dict(zip(m, x))
    for j, n in ((1, "lift"), (2, "elbow"), (3, "wrist")):
        off[j] = k.get(n, 0) * D
    p = tip(pt, off)
    if "len" in k:
        extra += k["len"] * G.d.site("pen_tip").xmat.reshape(3, 3)[2, 0]  # 指尖比模型长/短
    if "tiltx" in k:
        extra += p[0] * np.tan(k["tiltx"] * D)
    if "tilty" in k:
        extra += p[1] * np.tan(k["tilty"] * D)
    return p[2] - T0 + k.get("h", 0) + extra


def fit(pts, m):
    if not m:
        return np.zeros(0)
    x = np.zeros(len(m))
    w = np.array([1 / 3 if n in ("lift", "elbow", "wrist") else 0 for n in m])
    f = lambda x: np.array([height(p, m, x) for p in pts])
    for _ in range(6):
        r = f(x)
        J = np.column_stack([(f(x + e) - f(x - e)) / 0.1 for e in np.eye(len(m)) * 0.05])
        s = np.linalg.lstsq(np.vstack([J, np.diag(w)]), -np.r_[r, w * x], rcond=None)[0]
        x = x + s
        if np.abs(s).max() < 1e-3:
            break
    return x


MODELS = [
    (),
    ("h",),
    ("len",),
    ("tiltx",),
    ("tiltx", "h"),
    ("tiltx", "tilty", "h"),
    ("lift",),
    ("elbow",),
    ("wrist",),
    ("lift", "elbow"),
    ("lift", "h"),
    ("elbow", "h"),
    ("lift", "len"),
    ("elbow", "len"),
    ("lift", "elbow", "wrist"),
]
rms = lambda e: float(np.sqrt(np.mean(np.square(e))))


def job(m):
    new, old = load()
    x = fit(new, m)
    L = []
    for c in itertools.combinations(range(7), 2):
        y = fit([p for i, p in enumerate(new) if i not in c], m)
        L += [height(new[i], m, y) for i in c]
    return (
        m,
        x,
        [height(p, m, x) for p in new],
        rms(L),
        np.abs(L).max(),
        [height(p, m, x) for p in old],
    )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    new, _ = load()
    z = np.array([height(p, (), ()) for p in new])
    print("raw new touches", z.round(1), "mean", z.mean().round(1), "spread", np.ptp(z).round(1))
    print(
        f"{'model':18s}{'params':28s}{'fit rms':>8s}{'L2O rms':>8s}{'L2O max':>8s}{'old5 rms':>9s}  old5 residuals"
    )
    with ProcessPoolExecutor(6) as ex:
        for m, x, r, l, lm, o in ex.map(job, MODELS):
            print(
                f"{'+'.join(m) or 'none':18s}{str(x.round(1)):28s}{rms(r):8.1f}{l:8.1f}{lm:8.1f}{rms(o):9.1f}  {np.round(o, 1)}",
                flush=True,
            )
