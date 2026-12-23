"""SO-101 的正运动学和雅可比矩阵。

这里只把 MuJoCo 当作运动学库来用，不做物理仿真，所以真机上也能照用。
关节角单位是弧度，零位按官方 new_calib 约定（每个关节行程的中点）。
"""

from pathlib import Path

import mujoco
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def build_spec(pen_length: float) -> mujoco.MjSpec:
    """读取官方模型，在夹爪上加一支笔。官方文件本身不改动。"""
    # 用 Python 读文件再交给 MuJoCo，这样 Windows 上路径里有中文（如“桌面”）也不影响
    files = {f.name: f.read_bytes() for f in MODEL_DIR.rglob("*") if f.suffix in (".xml", ".stl")}
    if not any(name.endswith(".stl") for name in files):
        raise FileNotFoundError("缺少模型网格，请先运行 so101_house_sim/fetch_model.py")
    spec = mujoco.MjSpec.from_string(files["scene.xml"].decode(), include=files)
    spec.assets = {k: v for k, v in files.items() if k.endswith(".stl")}
    gripper = spec.body("gripper")
    frame = spec.site("gripperframe")
    # gripperframe 的 x 轴就是夹爪伸出的方向，即夹爪坐标系的 -z
    tip = np.array(frame.pos) + np.array([0.0, 0.0, -pen_length])
    gripper.add_site(name="pen_tip", pos=tip, quat=frame.quat, size=[0.001] * 3, group=3)
    gripper.add_geom(
        name="pen",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.004, 0, 0],
        fromto=[*(tip + [0, 0, 0.004]), *(np.array(frame.pos) + [0, 0, 0.03])],
        rgba=[0.1, 0.25, 0.8, 1],
        contype=0,
        conaffinity=0,
        mass=0.008,
    )
    spec.worldbody.add_geom(  # 白纸，只用来显示
        name="paper",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.075, 0.105, 0.0002],
        pos=[0.215, 0, 0.0002],
        rgba=[0.97, 0.97, 0.95, 1],
        contype=0,
        conaffinity=0,
        mass=0,
    )
    return spec


class Kinematics:
    def __init__(self, pen_length: float):
        self.model = build_spec(pen_length).compile()
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(n) for n in ARM_JOINTS]
        self._qadr = np.array([j.qposadr[0] for j in joints])
        self._dadr = np.array([j.dofadr[0] for j in joints])
        self.limits = np.array([j.range for j in joints])  # 5x2
        self._site = self.model.site("pen_tip").id
        self._lift = self.model.joint("shoulder_lift").id

    def _update(self, q):
        self.data.qpos[self._qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def pose(self, q):
        """返回笔尖位置和姿态矩阵。姿态的第一列是笔的指向。"""
        self._update(q)
        return self.data.site_xpos[self._site].copy(), self.data.site_xmat[self._site].reshape(
            3, 3
        ).copy()

    def task_axes(self, q):
        """5 个关节能控制的两个转动方向（2x3）：手臂平面内的俯仰、绕笔轴的自转。

        第三个方向是笔往手臂平面外侧倾，SO-101 少一个关节，控制不了。
        """
        _, R = self.pose(q)
        return np.vstack([self.data.xaxis[self._lift], R[:, 0]])

    def reduced_jacobian(self, q):
        """5x5 雅可比：前三行是位置，后两行是 task_axes 上的角速度。"""
        axes = self.task_axes(q)
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self._site)
        return np.vstack([jp[:, self._dadr], axes @ jr[:, self._dadr]])
