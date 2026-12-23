"""仿真手臂。以后换真机，只要另写一个有 read() 和 write() 的类。"""

import mujoco
import numpy as np

from .kinematics import ARM_JOINTS, build_spec

ENCODER_STEP = 2 * np.pi / 4096


class SimArm:
    def __init__(self, pen_length, q_start, dt, torque_scale=1.0, glitch_rate=0.0, seed=0):
        self.model = build_spec(pen_length).compile()
        self.data = mujoco.MjData(self.model)
        self.model.actuator_forcerange[:] *= torque_scale
        self.model.actuator_forcelimited[:] = 1
        self._q = np.array([self.model.joint(n).qposadr[0] for n in ARM_JOINTS])
        self._u = np.array([self.model.actuator(n).id for n in ARM_JOINTS])
        self._site = self.model.site("pen_tip").id
        self._substeps = round(dt / self.model.opt.timestep)
        self._rng, self._glitch_rate = np.random.default_rng(seed), glitch_rate
        self.peak_torque = np.zeros(len(ARM_JOINTS))
        self.contacts = set()
        self.data.qpos[self._q] = q_start
        self.data.ctrl[self._u] = q_start
        mujoco.mj_forward(self.model, self.data)

    def read(self):
        """关节角，带编码器分辨率；可按概率加入单次跳变。"""
        q = np.round(self.data.qpos[self._q] / ENCODER_STEP) * ENCODER_STEP
        if self._rng.random() < self._glitch_rate:
            q[self._rng.integers(len(q))] += self._rng.choice([-1, 1]) * self._rng.uniform(0.3, 1.5)
        return q

    def write(self, q_target):
        self.data.ctrl[self._u] = q_target
        for _ in range(self._substeps):
            mujoco.mj_step(self.model, self.data)
            self.peak_torque = np.maximum(
                self.peak_torque, np.abs(self.data.actuator_force[self._u])
            )
            for c in self.data.contact[: self.data.ncon]:
                self.contacts.add(
                    tuple(
                        sorted(
                            self.model.body(self.model.geom_bodyid[g]).name
                            for g in (c.geom1, c.geom2)
                        )
                    )
                )

    def true_tip(self):
        """笔尖真实位置，只用来评估误差，控制器看不到。"""
        return self.data.site_xpos[self._site].copy()

    def true_pen_dir(self):
        return self.data.site_xmat[self._site].reshape(3, 3)[:, 0].copy()
