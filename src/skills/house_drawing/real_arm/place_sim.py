"""带静摩擦的画房子仿真，可改位置 (x, y)、夹爪前倾角、高度。只计算，不连接手臂。"""

import sys
import numpy as np, mujoco
import arm
from arm import RAD
from so101_house.controller import CartesianController, ControlConfig, SafetyStop, solve_ik
from so101_house.draw_house import Q_SEED
from so101_house.kinematics import ARM_JOINTS, Kinematics, build_spec
from so101_house.trajectory import HouseConfig, cartesian_path

TABLE, DT = -0.0024, 0.02
STROKES = np.cumsum([0, 300, 300, 300, 300, 424, 212, 212, 424])
SETS = {
    "A": dict(fs=12, ratio=0.3, kv=0.3),
    "B": dict(fs=14, ratio=0.5, kv=0.5),
    "C": dict(fs=10, ratio=0.3, kv=0.3),
    "D": dict(fs=14, ratio=0.3, kv=0.3),
    "E": dict(fs=12, ratio=0.3, kv=0.6),
}


def rot(deg):
    s, c = np.sin(np.radians(deg)), np.cos(np.radians(deg))
    return np.array([[s, 0, c], [0, 1, 0], [-c, 0, s]])


def reference(x, y, tilt, z, kin=None):
    """每一拍的目标点、前馈速度、关节参考；走不通就抛 SafetyStop。y 不为 0 时夹爪朝向随底座转。"""
    kin = kin or Kinematics(0.0)
    c = ControlConfig(max_joint_speed=0.25)
    path = [
        s
        for s in cartesian_path(
            HouseConfig(origin_x=x, center_y=y, z_paper=TABLE + z, lift=0.02), DT
        )
        if s[2]
    ]
    q, refs = Q_SEED + [0, 0, 0, -np.radians(tilt), 0], []
    for p, _, _ in path:
        q = solve_ik(kin, p, rot(tilt), q, c)
        refs.append(q)
    return path, np.array(refs), c


def simulate(job):  # job = (x, y, 倾角, 高度, P 倍数, 参数组, 随机种子)
    x, y, tilt, z, gain, pset, seed = job
    try:
        kin = Kinematics(0.0)
        path, refs, c = reference(x, y, tilt, z, kin)
    except SafetyStop:
        return job, None
    p = dict(SETS[pset])
    rng = np.random.default_rng(seed)
    kp = 5.8
    m = build_spec(0.0).compile()
    d = mujoco.MjData(m)
    m.geom("floor").pos[2] = -1
    adr = np.array([m.joint(n).qposadr[0] for n in ARM_JOINTS])
    u = [m.actuator(n).id for n in ARM_JOINTS]
    K = kp * gain
    m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1], m.actuator_biasprm[:, 2] = K, -K, -p["kv"]
    m.dof_damping[adr] = 0.1
    fs = kp * p["fs"] * RAD * rng.uniform(0.8, 1.2, 5)
    d.qpos[adr] = refs[0]
    mujoco.mj_forward(m, d)
    sag = d.qfrc_bias[adr] / K
    d.qpos[adr] = refs[0] + rng.uniform(-6, 6, 5) * RAD
    c.max_pos_error = 0.05
    ctl = CartesianController(kin, c, refs[0] + sag)
    out = []
    R = rot(tilt)
    for pd, v, _ in path:
        d.ctrl[u] = np.rint(ctl.step(np.rint(d.qpos[adr] / RAD) * RAD, pd, v, R) / RAD) * RAD
        for _ in range(round(DT / m.opt.timestep)):
            w = np.abs(d.qvel[adr])
            m.dof_frictionloss[adr] = fs * (
                p["ratio"] + (1 - p["ratio"]) * np.exp(-((w / 0.03) ** 2))
            )
            mujoco.mj_step(m, d)
        out.append(kin.pose(np.rint(d.qpos[adr] / RAD) * RAD)[0] - pd)
    return job, strokes(np.array(out) * 1000)


def strokes(e):
    """每一笔的 RMS、总 RMS、最大、平面 RMS、竖直 RMS。"""
    n = np.linalg.norm(e, axis=1)
    r = lambda v: float(np.sqrt(np.mean(np.square(v))))
    s = STROKES * len(n) // STROKES[-1]
    return dict(
        strokes=[r(n[a:b]) for a, b in zip(s[:-1], s[1:])],
        rms=r(n),
        max=float(n.max()),
        xy=r(np.linalg.norm(e[:, :2], axis=1)),
        z=r(e[:, 2]),
        p95=float(np.percentile(n, 95)),
    )
