"""整个任务的流程。只通过 arm.read() / arm.write() 接触手臂。"""

import numpy as np

from .controller import CartesianController, ControlConfig, ReadingFilter, SafetyStop, solve_ik
from .kinematics import Kinematics
from .trajectory import PEN_DOWN, HouseConfig, cartesian_path, house_points, joint_path

# 逆解的初始猜测：手臂抬起、夹爪朝下
Q_SEED = np.array([0.0, -0.4, 0.4, 1.5, 0.0])


def preflight(kin: Kinematics, house: HouseConfig, ctrl: ControlConfig):
    """动之前先算一遍整条轨迹：都能到达、不碰限位、不靠近奇异。

    返回起点上方的关节角、最小奇异值、离关节限位的最小距离。
    """
    q = q_above = solve_ik(kin, house_points(house)[0] + [0, 0, house.lift], PEN_DOWN, Q_SEED, ctrl)
    sigma, margin = np.inf, np.inf
    for i, (p, _, _) in enumerate(cartesian_path(house, ctrl.dt)):
        if i % 10:
            continue
        q = solve_ik(kin, p, PEN_DOWN, q, ctrl)
        sigma = min(sigma, np.linalg.svd(kin.reduced_jacobian(q), compute_uv=False)[-1])
        margin = min(margin, np.min(np.minimum(q - kin.limits[:, 0], kin.limits[:, 1] - q)))
    if sigma < 0.02:
        raise SafetyStop(f"轨迹太靠近奇异位形（最小奇异值 {sigma:.3f}）")
    return q_above, sigma, margin


def draw_house(arm, kin, house: HouseConfig, ctrl: ControlConfig, on_step=lambda **k: None):
    """去起点上方 → 落笔 → 画房子 → 抬笔 → 回到出发姿态。

    出现 SafetyStop 时手臂停在最后一个目标位置，扭矩保持。
    """
    q_above, *_ = preflight(kin, house, ctrl)
    read = ReadingFilter(ctrl)
    q_home = read.start(arm.read)

    def follow_joints(q_from, q_to):
        for q in joint_path(q_from, q_to, ctrl.max_joint_speed, ctrl.dt):
            q_meas = read(arm.read())
            if np.max(np.abs(q - q_meas)) > ctrl.max_lead:
                raise SafetyStop("关节跟不上目标")
            arm.write(q)
            on_step(phase="move", p_des=None, drawing=False)

    follow_joints(q_home, q_above)
    controller = CartesianController(kin, ctrl, q_above)
    for p_des, v_ff, drawing in cartesian_path(house, ctrl.dt):
        arm.write(controller.step(read(arm.read()), p_des, v_ff, PEN_DOWN))
        on_step(phase="draw" if drawing else "pen", p_des=p_des, drawing=drawing)
    follow_joints(controller.q_target, q_home)
    return read.rejected
