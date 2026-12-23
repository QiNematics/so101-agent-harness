"""从手臂现在的姿势，检查几个位置的整条路径：离舵机实测限位的余量、各部件离底座的距离。只读，不动。"""

import numpy as np, mujoco, io, contextlib
from concurrent.futures import ProcessPoolExecutor
import draw_real as dr
from arm import RealArm, RAD
from geometry import Geometry, gripper_angle
from zero_fit import load_fit

N = ["pan", "lift", "elbow", "wrist", "roll"]


def job(a):
    x, tilt, q0, grip, raw, mid, lim = a
    f = load_fit()
    dr.set_tilt(tilt)
    c = dr.ControlConfig(max_joint_speed=0.25)
    h = dr.HouseConfig(origin_x=x, z_paper=f["table_z"] + 0.08, lift=0.02)
    kin, g = dr.Kinematics(0.0), Geometry(0.0)
    model = kin.limits.copy()
    kin.limits = np.column_stack(
        [np.maximum(model[:, 0], lim[:, 0]), np.minimum(model[:, 1], lim[:, 1])]
    )
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            p = dr.plan(kin, g, q0, grip, h, c, f["table_z"])
            log, _ = dr.run(
                dr.SoftSim(0.0, q0, c.dt, f["table_z"] - 0.003, 6), kin, q0, *p, h, c, 32
            )
    except dr.SafetyStop as e:
        return x, tilt, str(e)
    ph = np.array([r[1] for r in log])
    Q = np.array([r[4] for r in log])
    C = np.array([r[3] for r in log])
    t = Q / RAD + mid
    out = [f"\n== x {x} tilt {tilt}: {buf.getvalue().strip().splitlines()[0]}"]
    for k in range(5):
        lo, hi = (t[:, k] - raw[k, 0]) * RAD, (raw[k, 1] - t[:, k]) * RAD
        m = np.minimum(lo, hi)
        i = m.argmin()
        mm = np.minimum(Q[:, k] - model[k, 0], model[k, 1] - Q[:, k]).min()
        cm = np.minimum(C[:, k] - lim[k, 0], lim[k, 1] - C[:, k]).min()
        out.append(
            f"  {N[k]:5s} 离实测限位最少 {np.degrees(m[i]):5.1f}° ({'下' if lo[i] < hi[i] else '上'}端, 阶段 {ph[i]}, {i * 0.02:.1f}s)；目标值离限位 {np.degrees(cm):5.1f}°；离模型限位 {np.degrees(mm):5.1f}°；范围 {np.degrees(Q[:, k].min()):.0f}..{np.degrees(Q[:, k].max()):.0f}"
        )
    m = g.m
    B = {
        b: [
            i
            for i in range(m.ngeom)
            if m.body(m.geom_bodyid[i]).name == b
            and m.geom_type[i] == 7
            and (m.geom_contype[i] or m.geom_conaffinity[i] or 1)
        ]
        for b in (
            "base",
            "shoulder",
            "upper_arm",
            "lower_arm",
            "wrist",
            "gripper",
            "moving_jaw_so101_v1",
        )
    }
    ft = np.zeros(6)
    D = {}
    for i in range(0, len(Q), 60):
        if ph[i] == "rest":
            continue
        g.set(Q[i], grip)
        for u, v in (
            ("base", "lower_arm"),
            ("base", "wrist"),
            ("base", "gripper"),
            ("base", "moving_jaw_so101_v1"),
            ("shoulder", "lower_arm"),
            ("shoulder", "wrist"),
            ("shoulder", "gripper"),
            ("upper_arm", "wrist"),
            ("upper_arm", "gripper"),
            ("lower_arm", "gripper"),
        ):
            d = min(mujoco.mj_geomDistance(m, g.d, a, b, 0.3, ft) for a in B[u] for b in B[v])
            D[(u, v)] = min(D.get((u, v), (9, "")), (d, ph[i]))
    out.append(
        "  部件最小距离 mm（凸包，偏保守）："
        + ", ".join(
            f"{u}-{v} {d * 1000:.0f}({p})"
            for (u, v), (d, p) in sorted(D.items(), key=lambda z: z[1][0])[:7]
        )
    )
    return x, tilt, "\n".join(out)


if __name__ == "__main__":
    f = load_fit()
    a = RealArm(offset=f["offset"])
    q0 = a._median()
    g = Geometry(0.0)
    grip = gripper_angle(a.gripper_ticks(), a.grip_limits, g.m)
    print(
        "扭矩",
        a.torque_flags(),
        "姿势",
        np.degrees(q0).round(1),
        "刻度",
        (q0 / RAD + a.mid).round(),
    )
    A = [
        (x, t, q0, grip, a.raw_limits, a.mid, a.limits)
        for x, t in (
            (0.22, 45),
            (0.17, 20),
            (0.17, 25),
            (0.17, 30),
            (0.18, 20),
            (0.18, 25),
            (0.18, 30),
        )
    ]
    a.close()
    with ProcessPoolExecutor(7) as ex:
        for *_, s in ex.map(job, A):
            print(s)
