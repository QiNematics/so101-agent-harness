"""用真机的目标值开环重放，拟合每个关节的摩擦。第 1-3 次拟合，第 4 次只用来检验。"""

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from paths import record
import json, itertools
import os, numpy as np, mujoco

LAG = int(os.environ.get("LAG", 0))
OUT = (
    "fit_measured.json" if os.environ.get("LAT") else f"fit_lag{LAG}.json" if LAG else "fit.json"
)  # 指令延迟几拍
from concurrent.futures import ProcessPoolExecutor
from arm import RAD
from so101_house.kinematics import build_spec, ARM_JOINTS
from servo import Servo

RUNS = {"run1_p16": 1, "run2_p32": 2, "run3_p32_newcal": 2, "run4_p32_newcal_near": 2}


def grav(Q):
    m = build_spec(0.0).compile()
    d = mujoco.MjData(m)
    a = [m.joint(n).qposadr[0] for n in ARM_JOINTS]
    o = []
    for q in Q:
        d.qpos[a] = q
        mujoco.mj_forward(m, d)
        o.append(d.qfrc_bias[a].copy())
    return np.array(o)


def load(f):
    L = np.load(record(f"{f}.npz"))
    d = L["phase"] == "draw"
    return L["q_cmd"][d] / RAD, L["q_meas"][d] / RAD, grav(L["q_meas"][d])


def stat(y):
    """静止比例、跳动中位数、跳动 90%。y: (拍)"""
    y = np.rint(y)
    s = np.flatnonzero(np.diff(np.r_[0, (np.diff(y) == 0).astype(int), 0]))
    R = [(i, j) for i, j in zip(s[::2], s[1::2]) if j - i >= 10]
    J = [abs(y[min(j + 5, len(y) - 1)] - y[j]) for i, j in R] or [0]
    return sum(j - i for i, j in R) / len(y) * 100, float(np.median(J)), float(np.percentile(J, 90))


def replay(c, q, G, g, P):
    s = Servo(np.full(len(P), q[0]), P[:, 0], P[:, 0] * P[:, 1], P[:, 2], g, vmin=P[:, 5])
    out = []
    for i in range(len(c)):
        out.append(s.step(c[max(0, i - LAG)], G[i] * P[:, 3] + P[:, 4]))
    return np.array(out)


def job(k):
    D = {f: load(f) for f in RUNS}
    rng = np.random.default_rng(k)
    n = 3000
    P = np.column_stack(
        [
            rng.uniform(2, 26, n),
            rng.uniform(0.1, 1, n),
            np.exp(rng.uniform(np.log(0.01), np.log(0.4), n)),
            rng.uniform(60, 180, n),
            rng.uniform(-6, 6, n),
            np.exp(rng.uniform(np.log(2), np.log(120), n)),
        ]
    )
    for it in range(3):
        E = np.zeros(len(P))
        for f, g in list(RUNS.items())[:3]:
            c, q, G = D[f]
            Y = replay(c[:, k], q[:, k], G[:, k], g, P)
            w = 1.0
            E += np.sqrt(((Y - q[:, k : k + 1]) ** 2).mean(0))
            if it:
                st = np.array([stat(Y[:, j]) for j in range(len(P))])
                r = stat(q[:, k])
                E += (
                    np.abs(st[:, 0] - r[0]) / 10
                    + np.abs(st[:, 1] - r[1]) / 2
                    + np.abs(st[:, 2] - r[2]) / 5
                )
        b = np.argsort(E)[:25]
        best = P[b]
        if it < 2:
            P = np.vstack(
                [best, np.repeat(best, 16, 0) * np.exp(rng.normal(0, 0.15 / (it + 1), (400, 6)))]
            )
            P[:, 1] = np.minimum(P[:, 1], 1)
    p = best[0]
    rows = []
    for f, g in RUNS.items():
        c, q, G = D[f]
        y = replay(c[:, k], q[:, k], G[:, k], g, p[None])[:, 0]
        hold = np.sqrt(np.mean((c[:, k] - G[:, k] * p[3] / g - p[4] / g - q[:, k]) ** 2))
        rows.append(
            (
                f,
                round(float(np.sqrt(np.mean((y - q[:, k]) ** 2))), 2),
                round(float(hold), 2),
                np.round(stat(q[:, k]), 0).tolist(),
                np.round(stat(y), 0).tolist(),
            )
        )
    return k, best[:10].tolist(), rows


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        R = list(ex.map(job, range(5)))
    for k, b, rows in R:
        print(
            ["pan", "lift", "elbow", "wrist", "roll"][k],
            "fs %.1f ratio %.2f tau %.3f grav %.0f/Nm bias %.1f vmin %.0f" % tuple(b[0]),
            " 前10组范围 fs",
            np.ptp([x[0] for x in b]).round(1),
            "ratio",
            np.ptp([x[1] for x in b]).round(2),
        )
        for r in rows:
            print(
                "   ",
                r[0],
                "重放误差",
                r[1],
                "无摩擦时",
                r[2],
                "真机[静止%,跳,跳90]",
                r[3],
                "模型",
                r[4],
            )
    json.dump(
        {str(k): b for k, b, _ in R}, open(__import__("pathlib").Path(__file__).with_name(OUT), "w")
    )
