"""7 个高度 + 1 个尺子距离一起拟合。底板前沿中点 = (64.6, 0) mm。
规则（先定）：高度噪声 2 mm，尺子和读数噪声 7 mm，关节弱先验 3°，连杆长度弱先验 3 mm。
评分：留出 2 个高度点的误差（距离始终参与），以及距离残差。只计算。"""

import itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from zero_models import D, G, T0, load

EDGE, DIST, SH, SD = 64.6, 220.0, 2.0, 7.0
POSE = (
    np.radians([-11.03, 29.47 + 1.91, -4.0, 71.6, -0.22]),
    np.radians(-9.1),
)  # 量距离时的姿态，未修正
PRIOR = dict(lift=3, elbow=3, wrist=3, upper=3, fore=3)


def point(pt, m, x):
    k = dict(zip(m, x))
    off = np.zeros(5)
    for j, n in ((1, "lift"), (2, "elbow"), (3, "wrist")):
        off[j] = k.get(n, 0) * D
    p = G.lowest(pt[0] + off, pt[1], only=("gripper", "moving_jaw_so101_v1")) * 1000
    b = {n: G.d.body(n).xpos.copy() for n in ("upper_arm", "lower_arm", "wrist")}
    for n, i, j in (("upper", "upper_arm", "lower_arm"), ("fore", "lower_arm", "wrist")):
        u = b[j] - b[i]
        p = p + k.get(n, 0) * u / np.linalg.norm(u)
    if "tilt" in k:
        p = p + [0, 0, p[0] * np.tan(k["tilt"] * D)]
    return p + [0, 0, k.get("h", 0) - T0]


def dist(m, x):
    p = point(POSE, m, x)
    return np.hypot(p[0] - EDGE, p[1])


def fit(pts, m, use_d=True):
    x = np.zeros(len(m))
    w = np.array([1 / PRIOR[n] if n in PRIOR else 0 for n in m])
    f = lambda x: np.r_[
        [point(p, m, x)[2] / SH for p in pts], [(dist(m, x) - DIST) / SD] if use_d else [], w * x
    ]
    for _ in range(8):
        J = np.column_stack([(f(x + e) - f(x - e)) / 0.1 for e in np.eye(len(m)) * 0.05])
        s = np.linalg.lstsq(J, -f(x), rcond=None)[0]
        x = x + s
        if np.abs(s).max() < 1e-3:
            break
    return x, np.linalg.inv(J.T @ J + 1e-12 * np.eye(len(m)))


MODELS = [
    ("elbow",),
    ("lift", "elbow"),
    ("elbow", "wrist"),
    ("lift", "elbow", "wrist"),
    ("elbow", "h"),
    ("elbow", "fore"),
    ("elbow", "upper"),
    ("tilt",),
    ("tilt", "elbow"),
    ("lift",),
    ("lift", "wrist"),
    ("lift", "h"),
]
rms = lambda e: float(np.sqrt(np.mean(np.square(e))))


def job(m):
    new, old = load()
    x0, _ = fit(new, m, False)
    x, C = fit(new, m)
    L = []
    for c in itertools.combinations(range(7), 2):
        y, _ = fit([p for i, p in enumerate(new) if i not in c], m)
        L += [point(new[i], m, y)[2] for i in c]
    return (
        m,
        dist(m, x0),
        x,
        np.sqrt(np.diag(C)),
        rms([point(p, m, x)[2] for p in new]),
        rms(L),
        rms([point(p, m, x)[2] for p in old]),
        dist(m, x),
    )


if __name__ == "__main__":
    print(
        f"{'model':18s}{'dist from heights only':>23s} | with ruler: params ± | fit, L2O, old5 rms | dist"
    )
    with ProcessPoolExecutor(6) as ex:
        for m, d0, x, s, r, l, o, d in ex.map(job, MODELS):
            print(
                f"{'+'.join(m):18s}{d0:12.0f} ({d0 - DIST:+.0f}) | {' '.join(f'{a:+.1f}±{b:.1f}' for a, b in zip(x, s)):28s} | {r:.1f} {l:.1f} {o:.1f} | {d:.0f} ({d - DIST:+.0f})",
                flush=True,
            )
