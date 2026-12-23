"""闭环仿真：准静态摩擦模型 + 各种路径和控制器。只计算，不连接手臂。"""

import os, sys, json

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from paths import record
from functools import lru_cache
from pathlib import Path
import numpy as np, mujoco
from arm import RAD
from so101_house.controller import CartesianController, ControlConfig, SafetyStop, solve_ik
from so101_house.draw_house import Q_SEED
from so101_house.kinematics import ARM_JOINTS, Kinematics, build_spec
from so101_house.trajectory import HouseConfig, cartesian_path, house_points
from servo import Servo
from shake import swings

DT, TABLE = 0.02, -0.0024
FIT = {
    int(k): np.array(v)
    for k, v in json.load(open(Path(__file__).parent / os.environ.get("FIT", "fit.json"))).items()
}
NOM = np.array([FIT[k][0] for k in range(5)])  # 控制器知道的摩擦：最佳一组
PLACES = {"standard": (0.22, 45), "near": (0.17, 20)}


def rot(deg):
    s, c = np.sin(np.radians(deg)), np.cos(np.radians(deg))
    return np.array([[s, 0, c], [0, 1, 0], [-c, 0, s]])


def timed(pts, kind, v, acc, r):
    """kind: quintic 每笔起停；trap 每笔梯形速度，起停很短；blend 匀速过角，圆角离顶点约 r。返回 位置, 速度。"""
    P = []
    if kind == "trap":
        for a, b in zip(pts[:-1], pts[1:]):
            L = np.linalg.norm(b - a)
            ta = v / acc
            T = L / v + ta
            n = round(T / DT)
            t = np.arange(1, n + 1) * (T / n)
            s = np.where(
                t < ta,
                acc * t * t / 2,
                np.where(t < T - ta, v * (t - ta / 2), L - acc * (T - t) ** 2 / 2),
            )
            P += [a + (b - a) / L * x for x in s]
    else:  # 折线以恒速走，再用时间窗平均 -> 角上抛物线过渡
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        S = np.r_[0, np.cumsum(seg)]
        w = 4 * r / v  # 直角处离顶点 v*w/4*sqrt2/... 实际圆角另算
        T = S[-1] / v
        t = np.arange(1, round((T + w) / DT) + 1) * DT
        u = (np.arange(40) + 0.5) / 40 * w
        s = np.clip((t[:, None] - u) * v, 0, S[-1])
        P = np.stack([np.interp(s, S, pts[:, i]).mean(1) for i in range(3)], 1)
    P = np.array(P)
    return P, np.gradient(P, DT, axis=0)


@lru_cache(None)
def reference(place, kind="quintic", v=0.01, acc=0.1, r=0.0005):
    x, tilt = PLACES[place]
    h = HouseConfig(origin_x=x, z_paper=TABLE + 0.08, lift=0.02)
    c = ControlConfig(max_joint_speed=0.25)
    k = Kinematics(0.0)
    if kind == "quintic":
        h.draw_speed = v
        s = [a for a in cartesian_path(h, DT) if a[2]]
        P, V = np.array([a[0] for a in s]), np.array([a[1] for a in s])
    else:
        P, V = timed(house_points(h), kind, v, acc, r)
    q, Q = Q_SEED + [0, 0, 0, -np.radians(tilt), 0], []
    for p in P:
        q = solve_ik(k, p, rot(tilt), q, c, tol=1e-5)
        Q.append(q)
    return P, V, np.array(Q), house_points(h)


BASE = dict(
    path=("quintic",),
    ctl="cart",
    fb=4.0,
    ff=0.0,
    v0=0.004,
    lead=0.0,
    dith=0,
    ki=1.5,
    kp=0.0,
    leak=0.0,
    db=0.0,
    gff=0.0,
    vlag=0.0,
    eps=0.0,
)


def simulate(job):
    """job = (方案 dict, 位置, P 倍数, 条件 dict)；条件：set 摩擦组, scale 随机幅度, jit, seed。"""
    o, place, g, cond = job
    o = {**BASE, **o}
    P, V, Q, _ = reference(place, *o["path"])
    rng = np.random.default_rng(cond["seed"])
    R = rot(PLACES[place][1])
    T = np.array([FIT[k][min(cond["set"], 9)] for k in range(5)]) * np.array(
        [[1], [1], [cond.get("elbow", 1.0)], [1], [1]]
    ) ** np.array([1, 0, 0, 0, 0, 0])
    sc = np.exp(cond["scale"] * rng.standard_normal((2, 5)))
    kin = Kinematics(0.0)
    c = ControlConfig(max_joint_speed=0.25, kp_pos=o["fb"], kp_ori=o["fb"], max_pos_error=0.05)
    m = kin.model
    d = mujoco.MjData(m)
    a = kin._qadr

    def G(q):
        d.qpos[a] = q
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        return d.qfrc_bias[a] * T[:, 3] + T[:, 4]

    g0 = G(Q[0])
    s = Servo(
        Q[0] / RAD + rng.uniform(-3, 3, 5),
        T[:, 0] * sc[0],
        T[:, 0] * T[:, 1] * sc[0] * np.clip(sc[1] ** 0.5, 0.7, 1.3 / 1),
        T[:, 2],
        g,
        rng,
        cond["jit"],
        800.0,
        T[:, 5],
    )
    if cond.get("dyn"):
        from plant import Dyn

        s = Dyn(s.q, T, sc[0], g, rng, cond["jit"], cond.get("vs", 0.03), cond.get("kn", 1.0))
        g0 = s.g0 * g
    vq = np.gradient(Q, DT, axis=0)
    n = len(P)
    ti = np.minimum(np.arange(n) + o.get("ahead", 0) / DT, n - 1)
    PA, VA, QA = (
        [np.interp(ti, np.arange(n), A[:, j]) for j in range(A.shape[1])] for A in (P, V, Q)
    )
    PA, VA, QA = np.array(PA).T, np.array(VA).T, np.array(QA).T
    qp = None
    L = round(o["lead"] / DT)
    fc = NOM[:, 0] * NOM[:, 1] * RAD / g * cond.get("know", 1.0)
    gn = lambda q: (d.qfrc_bias[a] * NOM[:, 3]) * RAD / g
    ctl = CartesianController(kin, c, Q[0] + g0 * RAD / g)
    corr = g0 * RAD / g
    meas, eff, cmds = [], [], []
    grav0 = None
    for i in range(n):
        qm = np.rint(s.q) * RAD
        vr = vq[min(i + L, n - 1)]
        gt = G(s.q * RAD)
        gm = gn(None)
        grav0 = gm if grav0 is None else grav0
        qx = qm if qp is None or not o.get("pred") else qm + (qm - qp) / DT * o["pred"]
        qp = qm
        if o["ctl"] == "cart":
            cmd = ctl.step(qx, PA[i], VA[i], R) + o["kp"] * (QA[i] - qx)
        else:
            e = Q[i] - qm
            e = np.sign(e) * np.maximum(np.abs(e) - o["db"] * RAD, 0)
            corr = np.clip(corr + DT * (o["ki"] * e - o["leak"] * (corr - g0 * RAD / g)), -0.2, 0.2)
            cmd = Q[i] + corr + o["kp"] * e
        cmd = cmd + o["gff"] * (gm - grav0) + o["vlag"] * NOM[:, 2] / g * vr
        cmd = cmd + o["ff"] * fc * np.tanh(vr / o["v0"])
        if o["eps"]:
            cmd = cmd + o["eps"] * fc * np.clip(
                (Q[min(i + L, n - 1)] - qm) / (o.get("w", 3) * RAD), -1, 1
            )
        if o.get("slew"):
            pv = Q[0] + g0 * RAD / g if not cmds else cmdf
            cmd = cmdf = pv + np.clip(cmd - pv, -o["slew"], o["slew"])
        if o["dith"]:
            cmd = cmd + o["dith"] * RAD * (1 if (i // 2) % 2 else -1)
        cmd = np.clip(cmd, qm - c.max_lead, qm + c.max_lead)
        ct = np.rint(cmd / RAD)
        s.step(cmds[max(0, i - cond["delay"])] if cond.get("delay") and i else ct, gt)
        meas.append(np.rint(s.q))
        eff.append(g * (ct - s.q))
        cmds.append(ct)
    return metrics(np.array(meas), np.array(cmds), np.array(eff), P, Q, kin, place, o)


def contour(X, P, corners):
    """每个点到它所在那一笔（允许相邻一笔）的最短三维距离 mm。"""
    near = np.array([np.argmin(np.linalg.norm(P[max(0, 0) :] - c, axis=1)) for c in corners])
    A, B = corners[:-1], corners[1:]
    prog = np.cumsum(np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)])
    S = (
        np.r_[0, np.cumsum(np.linalg.norm(B - A, axis=1))]
        * prog[-1]
        / np.linalg.norm(B - A, axis=1).sum()
    )
    k = np.clip(np.searchsorted(S, prog, "right") - 1, 0, len(A) - 1)
    D = []
    for o in (-1, 0, 1):
        j = np.clip(k + o, 0, len(A) - 1)
        a, b = A[j], B[j]
        t = np.clip(((X - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
        d = np.linalg.norm(X - a - t[:, None] * (b - a), axis=1)
        far = (o == -1) & (prog - S[k] > 0.01) | (o == 1) & (
            S[np.clip(k + 1, 0, len(S) - 1)] - prog > 0.01
        )
        D.append(np.where(far, 9, d))
    return np.min(D, 0) * 1000


def metrics(meas, cmds, eff, P, Q, kin, place, o):
    X = np.array([kin.pose(q * RAD)[0] for q in meas])
    e = (X - P) * 1000
    n = np.linalg.norm(e, axis=1)
    corners = house_points(HouseConfig(origin_x=PLACES[place][0], z_paper=TABLE + 0.08))
    r = lambda v: float(np.sqrt(np.mean(np.square(v))))
    v = np.median(np.linalg.norm(np.diff(P, axis=0), axis=1)[len(P) // 40 :]) / DT
    w = (
        max(3, round(0.005 / 0.0103 / DT * (0.0103 / max(v, 0.003))) | 1)
        if o["path"][0] != "quintic"
        else 25
    )
    pad = np.pad(e, ((w // 2, w // 2), (0, 0)), "edge")
    lo = np.column_stack([np.convolve(pad[:, i], np.ones(w) / w, "valid") for i in range(3)])
    C = contour(X, P, corners)
    st = np.array([__import__("fit").stat(meas[:, k]) for k in range(5)])
    W = 50
    sw = max(swings(meas[i : i + W, k], 4) for k in range(5) for i in range(0, len(meas) - W, 10))
    cn = np.array([np.linalg.norm(X - q, axis=1).min() * 1000 for q in corners[1:-1]])
    return dict(
        rms=r(n),
        max=float(n.max()),
        con=r(C),
        cmax=float(C.max()),
        jag=r(np.linalg.norm(e - lo, axis=1)),
        corner=float(cn.max()),
        still=st[:, 0].tolist(),
        jump=st[:, 1].tolist(),
        swings=sw,
        eff=float(np.abs(eff).max()),
        effr=float(np.sqrt((eff**2).mean(0)).max()),
        cmdv=float(np.abs(np.diff(cmds, axis=0)).sum(0).mean() / (len(P) * DT)),
        T=len(P) * DT,
        jv=float(np.abs(np.gradient(Q, DT, axis=0)).max()),
    )


KEYS = ("rms", "max", "con", "cmax", "jag", "corner", "eff", "effr", "cmdv", "swings")


def real(f, place, g):
    L = np.load(record(f"{f}.npz"))
    d = L["phase"] == "draw"
    q = np.rint(L["q_meas"][d] / RAD)
    c = L["q_cmd"][d] / RAD
    return metrics(
        L["q_meas"][d] / RAD,
        np.rint(c),
        g * (c - q),
        L["p_des"][d],
        L["q_ref"][d],
        Kinematics(0.0),
        place,
        BASE,
    )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    f = lambda m: (
        " ".join(f"{k} {m[k]:.2f}" for k in KEYS)
        + f" | 静止 {np.round(m['still']).astype(int)} 跳 {np.round(m['jump'], 1)}"
    )
    A = [
        ("run1_p16", "standard", 1),
        ("run2_p32", "standard", 2),
        ("run3_p32_newcal", "standard", 2),
        ("run4_p32_newcal_near", "near", 2),
    ]
    for a in A:
        print("真机", a[0], f(real(*a)))
    J = [
        ({}, p, g, dict(set=s % 10, scale=0.15, jit=j, seed=s))
        for p, g in (("standard", 1), ("standard", 2), ("near", 2))
        for j in (0.0, 0.15, 0.3)
        for s in range(8)
    ]
    with ProcessPoolExecutor(16) as ex:
        R = list(ex.map(simulate, J))
    for i in range(0, len(J), 8):
        M = {k: np.mean([r[k] for r in R[i : i + 8]], 0) for k in R[0]}
        print(
            "仿真",
            J[i][1],
            "P",
            16 * J[i][2],
            "jit",
            J[i][3]["jit"],
            f(M),
            " rms±%.2f" % np.std([r["rms"] for r in R[i : i + 8]]),
        )
