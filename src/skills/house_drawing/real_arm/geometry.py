"""模型里夹爪/笔的最低点，以及自碰撞检查。只计算。"""

import mujoco, numpy as np
import arm  # noqa: F401  设置路径
from so101_house.kinematics import ARM_JOINTS, build_spec


class Geometry:
    def __init__(self, pen):
        self.m = build_spec(pen).compile()
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(n).qposadr[0] for n in ARM_JOINTS]
        self.gadr = self.m.joint("gripper").qposadr[0]
        self.m.geom("floor").pos[2] = -5
        self.parts = []
        for g in range(self.m.ngeom):
            name = self.m.body(self.m.geom_bodyid[g]).name
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and name not in (
                "base",
                "shoulder",
            ):
                k = self.m.geom_dataid[g]
                a = self.m.mesh_vertadr[k]
                self.parts.append(
                    (g, name, self.m.mesh_vert[a : a + self.m.mesh_vertnum[k]].copy())
                )

    def set(self, q, grip=None):
        self.d.qpos[self.qadr] = q
        if grip is not None:
            self.d.qpos[self.gadr] = grip
        mujoco.mj_forward(self.m, self.d)

    def lowest(self, q, grip=None, only=None):
        """返回最低点的 (x, y, z)。only 可限定连杆名。"""
        self.set(q, grip)
        best = np.array([0, 0, np.inf])
        for g, name, v in self.parts:
            if only and name not in only:
                continue
            p = v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
            k = p[:, 2].argmin()
            if p[k, 2] < best[2]:
                best = p[k]
        return best

    def pen_z(self):
        return self.d.site("pen_tip").xpos[2]

    def contacts(self):
        return {
            tuple(sorted(self.m.body(self.m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)))
            for c in self.d.contact[: self.d.ncon]
        }


def gripper_angle(ticks, lim, m):
    lo, hi = m.joint("gripper").range
    return lo + (ticks - lim[0]) / (lim[1] - lim[0]) * (hi - lo)
