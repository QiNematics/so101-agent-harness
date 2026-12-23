"""用点桌面的数据拟合关节零位偏差。只计算。底座没垫高，桌面 = 底座底面。"""

import json
from paths import OLD_CAL
import numpy as np
from geometry import Geometry

h = json.loads((OLD_CAL / "hand_check_old_calibration.json").read_text(encoding="utf-8"))["touch"]
g = Geometry(0.0)
Q = np.array([t["q"] for t in h])
G = h[0]["grip"]
lows = []
for k in range(g.m.ngeom):
    if g.m.body(g.m.geom_bodyid[k]).name == "base" and g.m.geom_type[k] == 7:
        i = g.m.geom_dataid[k]
        a = g.m.mesh_vertadr[i]
        v = g.m.mesh_vert[a : a + g.m.mesh_vertnum[i]]
        g.set(Q[0], G)
        lows.append((v @ g.d.geom_xmat[k].reshape(3, 3).T + g.d.geom_xpos[k])[:, 2].min())
T = min(lows)


def z(off, idx=range(5)):
    return (
        np.array([g.lowest(Q[i] + off, G, only=("gripper", "moving_jaw_so101_v1"))[2] for i in idx])
        * 1000
    )


def fit(js, idx=range(5), ridge=0.0):
    x = np.zeros(len(js))
    full = lambda x: np.bincount(js, x, 5)
    for _ in range(15):
        r = z(full(x), idx) - T * 1000
        J = np.column_stack(
            [(z(full(x + e), idx) - z(full(x - e), idx)) / 2e-3 for e in np.eye(len(js)) * 1e-3]
        )
        A = np.vstack([J, ridge * np.eye(len(js))])
        b = np.concatenate([-r, -ridge * x])
        x = x + np.linalg.lstsq(A, b, rcond=None)[0]
    return x, z(full(x), idx) - T * 1000, np.linalg.cond(J)


def load_fit():
    raw = json.loads((OLD_CAL / "hand_check_old_calibration.json").read_text(encoding="utf-8"))
    J, W = [1, 2, 3], 1 / np.radians(3)
    full = lambda js, x: np.bincount(js, x, 5)
    x, r, _ = fit(J, ridge=W)
    loo = []
    for i in range(5):
        y, _, _ = fit(J, [k for k in range(5) if k != i], W)
        loo.append(z(full(J, y), [i])[0] - T * 1000)
    c = {"used": full(J, x)}  # “零位没有偏差”已被数据否定（残差 16-35 mm），不列入
    for n, js in dict(
        lift=[1], elbow=[2], lift_elbow=[1, 2], lift_wrist=[1, 3], elbow_wrist=[2, 3], all=J
    ).items():
        c[n] = full(js, fit(js)[0])
    xy = np.array([t["tip"][:2] for t in raw["touch"]])
    ok = np.ptp(xy, axis=0).min() > 0.06 and max(t["moved"] for t in raw["touch"]) < 0.02
    return dict(
        offset=c["used"],
        table_z=T,
        resid=r,
        loo=np.array(loo),
        candidates=c,
        match=raw["match"],
        spread_ok=ok,
    )
