"""带静摩擦的画线仿真，刚度和摩擦由真机日志估计。不连接手臂。"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco, numpy as np
import arm
from arm import RAD
from paths import record
from so101_house.controller import CartesianController, ControlConfig, solve_ik
from so101_house.kinematics import Kinematics, build_spec, ARM_JOINTS
from so101_house.trajectory import HouseConfig, cartesian_path

S = np.sqrt(0.5)
R = np.array([[S, 0, S], [0, 1, 0], [-S, 0, S]])
L = np.load(record("run1_p16.npz"))
D = L["phase"] == "draw"
REF, CMD, Q = L["q_ref"][D], L["q_cmd"][D], L["q_meas"][D]
Z = L["p_des"][D][0, 2]


def grav(m, d, adr, q):
    d.qpos[adr] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    return d.qfrc_bias[adr].copy()


def estimate():
    m = build_spec(0.0).compile()
    d = mujoco.MjData(m)
    adr = [m.joint(n).qposadr[0] for n in ARM_JOINTS]
    G = np.array([grav(m, d, adr, q) for q in Q[::10]])
    b = (CMD - Q)[::10]
    # 肩、肘的重力下垂 -> 舵机刚度 (N·m/rad)
    return {c: float((G[:, c] @ b[:, c]) / (b[:, c] @ b[:, c])) for c in (1, 2)}, np.abs(G).max(0)


def sim(job):
    name, o = job
    p = dict(
        kp=20.0, fs=12.0, ratio=0.5, kv=0.6, gain=1.0, ff=0.0, speed=0.01, fb=4.0, grav=0, seed=0
    )
    p.update(o)
    m = build_spec(0.0).compile()
    d = mujoco.MjData(m)
    m.geom("floor").pos[2] = -1
    adr = np.array([m.joint(n).qposadr[0] for n in ARM_JOINTS])
    u = [m.actuator(n).id for n in ARM_JOINTS]
    KP = p["kp"] * p["gain"]
    m.actuator_gainprm[:, 0] = KP
    m.actuator_biasprm[:, 1] = -KP
    m.actuator_biasprm[:, 2] = -p["kv"]
    m.dof_damping[adr] = 0.1
    fs = p["kp"] * p["fs"] * RAD * np.random.default_rng(p["seed"]).uniform(0.8, 1.2, 5)
    dt = 0.02
    c = ControlConfig(max_joint_speed=0.25, kp_pos=p["fb"], kp_ori=p["fb"], max_pos_error=0.05)
    kin = Kinematics(0.0)
    h = HouseConfig(origin_x=0.22, z_paper=Z, lift=0.02, draw_speed=p["speed"])
    path = [s for s in cartesian_path(h, dt) if s[2]]
    q = REF[0]
    refs = []
    for i, s in enumerate(path):
        q = solve_ik(kin, s[0], R, q, c)
        refs.append(q)
    refs = np.array(refs)
    m2 = build_spec(0.0).compile()
    d2 = mujoco.MjData(m2)
    sag = np.array([grav(m2, d2, adr, r) for r in refs]) / KP
    d.qpos[adr] = refs[0]
    ctl = CartesianController(kin, c, refs[0] + sag[0])
    n = round(dt / m.opt.timestep)
    out = []
    vref = np.gradient(refs, dt, axis=0)
    for i, (pd, v, _) in enumerate(path):
        qm = np.rint(d.qpos[adr] / RAD) * RAD
        cmd = ctl.step(qm, pd, v, R)
        if p["grav"] and i:
            ctl.q_target += sag[i] - sag[i - 1]
            cmd = ctl.q_target.copy()
        cmd = cmd + p["ff"] * p["fs"] * RAD / p["gain"] * np.tanh(vref[i] / 0.004)  # 静摩擦前馈
        d.ctrl[u] = np.rint(cmd / RAD) * RAD
        for _ in range(n):
            w = np.abs(d.qvel[adr])
            m.dof_frictionloss[adr] = fs * (
                p["ratio"] + (1 - p["ratio"]) * np.exp(-((w / 0.03) ** 2))
            )
            mujoco.mj_step(m, d)
        out.append(np.rint(d.qpos[adr] / RAD) * RAD)
    out = np.array(out)
    e = np.linalg.norm([kin.pose(a)[0] - s[0] for a, s in zip(out, path)], axis=1) * 1000
    return name, stats(out, e)


def stats(q, e):
    st = []
    jp = []
    for c in range(1, 4):
        y = np.rint(q[:, c] / RAD)
        s = np.flatnonzero(np.diff(np.r_[0, (np.diff(y) == 0).astype(int), 0]))
        r = [(i, j) for i, j in zip(s[::2], s[1::2]) if j - i >= 10]
        st.append(sum(j - i for i, j in r) / len(y) * 100)
        jp += [abs(y[min(j + 5, len(y) - 1)] - y[j]) for i, j in r]
    return f"mean {e.mean():.2f} rms {np.sqrt((e**2).mean()):.2f} p95 {np.percentile(e, 95):.2f} max {e.max():.2f} mm | still% {np.round(st)} jump med {np.median(jp or [0]):.0f} | {len(q) * 0.02:.0f}s"


if __name__ == "__main__":
    k, g = estimate()
    print("stiffness from sag N·m/rad (lift, elbow):", k, "max gravity torque", g.round(2))
    kin = Kinematics(0.0)
    print(
        "REAL     ",
        stats(
            Q, np.linalg.norm([kin.pose(a)[0] - p for a, p in zip(Q, L["p_des"][D])], axis=1) * 1000
        ),
    )
    kp = float(sys.argv[1]) if len(sys.argv) > 1 else k[2]
    base = dict(kp=kp)
    if len(sys.argv) <= 2:
        jobs = [
            (f"fs{f} ratio{r} kv{v}", dict(base, fs=f, ratio=r, kv=v))
            for f in (10, 14)
            for r in (0.3, 0.6)
            for v in (0.3, 1.0)
        ]
    else:
        base.update(fs=float(sys.argv[2]), ratio=float(sys.argv[3]), kv=float(sys.argv[4]))
        C = {
            "baseline": {},
            "P x2": dict(gain=2),
            "friction ff 70%": dict(ff=0.7),
            "gravity ff": dict(grav=1),
            "speed x2": dict(speed=0.02),
            "feedback x2": dict(fb=8),
            "feedback /2": dict(fb=2),
            "P x2 + ff 70% + grav": dict(gain=2, ff=0.7, grav=1),
        }
        jobs = [(f"{n:22s} seed{s}", dict(base, seed=s, **o)) for n, o in C.items() for s in (0, 1)]
    with ProcessPoolExecutor(8) as ex:
        for n, s in ex.map(sim, jobs):
            print(n, s, flush=True)
