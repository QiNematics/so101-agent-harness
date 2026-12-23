"""另一套独立的舵机模型：MuJoCo 完整动力学 + Stribeck 静摩擦，接口和 Servo 一样（刻度）。用来复查。"""

import numpy as np, mujoco
from servo import LAT, CAP
from arm import RAD
from so101_house.kinematics import ARM_JOINTS, build_spec


class Dyn:
    def __init__(s, q, T, sc, g, rng, jit, vs=0.03, kn=1.0):
        m = s.m = build_spec(0.0).compile()
        s.d = mujoco.MjData(m)
        m.geom("floor").pos[2] = -1
        K1 = 5.8 * kn
        K = K1 * g
        s.a = np.array([m.joint(n).qposadr[0] for n in ARM_JOINTS])
        s.u = [m.actuator(n).id for n in ARM_JOINTS]
        m.actuator_gainprm[:, 0] = K
        m.actuator_biasprm[:, 1] = -K
        m.actuator_biasprm[:, 2] = 0
        s.fs, s.fc = 5.8 * RAD * T[:, 0] * sc, 5.8 * RAD * T[:, 0] * T[:, 1] * sc
        m.dof_damping[s.a] = 5.8 * np.maximum(T[:, 2], 0.06)
        s.rng, s.jit, s.vs = rng, jit, vs
        s.th = s.fs.copy()
        s.was = np.zeros(5, bool)
        s.n = round(0.02 / m.opt.timestep)
        s.d.qpos[s.a] = np.asarray(q) * RAD
        s.q = np.array(q, float)
        mujoco.mj_forward(m, s.d)
        s.g0 = s.d.qfrc_bias[s.a] / K / RAD

    goal = None

    def step(s, cmd, _=None):
        cmd = np.asarray(cmd, float)
        dt = s.m.opt.timestep
        n = round(LAT / dt)
        if s.goal is None:
            s.old, s.goal = [cmd] * 4, cmd.copy()
        s.old = [cmd, *s.old[:3]]
        for j in range(s.n):
            s.goal = s.goal + np.clip(
                s.old[max(0, -((j - n) // s.n))] - s.goal, -CAP * dt, CAP * dt
            )
            s.d.ctrl[s.u] = s.goal * RAD
            w = np.abs(s.d.qvel[s.a])
            still = w < 2e-3
            new = still & ~s.was
            s.was = still
            if new.any():
                s.th = np.where(
                    new, np.maximum(s.fs * np.exp(s.jit * s.rng.standard_normal(5)), s.fc), s.th
                )
            s.m.dof_frictionloss[s.a] = s.fc + (s.th - s.fc) * np.exp(-((w / s.vs) ** 2))
            mujoco.mj_step(s.m, s.d)
        s.q = s.d.qpos[s.a] / RAD
        return s.q
