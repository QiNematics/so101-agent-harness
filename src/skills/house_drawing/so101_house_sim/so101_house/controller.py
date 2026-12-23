"""笛卡尔控制器：误差反馈 + 前馈 + 阻尼最小二乘，输出关节目标位置。

不依赖仿真。输入是测到的关节角，输出是下一拍的目标角，
正好对应 LeRobot 默认的位置控制方式。
"""

from dataclasses import dataclass

import numpy as np

from .kinematics import Kinematics


class SafetyStop(RuntimeError):
    """发现异常。调用方应保持当前目标位置，不要断扭矩，否则手臂会掉下来。"""


@dataclass
class ControlConfig:
    dt: float = 0.02  # 控制周期 [s]
    kp_pos: float = 4.0  # 与原脚本相同
    kp_ori: float = 4.0  # 原脚本是 0.2
    damping: float = 0.01  # 原脚本是 0.08
    max_joint_speed: float = 0.6  # [rad/s]
    limit_margin: float = 0.05  # 离关节限位至少留这么多 [rad]
    max_lead: float = 0.25  # 目标角最多领先实际角这么多 [rad]
    max_pos_error: float = 0.015  # 笔尖偏离超过它就停 [m]
    max_reading_jump: float = 0.10  # 相邻两次读数最多差这么多 [rad]
    max_bad_readings: int = 5  # 连续异常这么多次才停


def damped_least_squares(J, v, damping):
    return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(len(J)), v)


def rotation_error(R_cur, R_des):
    """把 R_cur 转到 R_des 的旋转向量，在底座坐标系里表示。"""
    R = R_des @ R_cur.T
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = np.linalg.norm(w), 0.5 * (np.trace(R) - 1)
    if s < 1e-9:
        if c < 0:
            raise SafetyStop("姿态误差接近 180 度，无法确定转动方向")
        return w
    return w / s * np.arctan2(s, c)


class ReadingFilter:
    """丢掉孤立的跳变读数；连续多次异常才报警。"""

    def __init__(self, cfg: ControlConfig):
        self.cfg, self.last, self.bad, self.rejected = cfg, None, 0, 0

    def start(self, read):
        """连读 5 次取中位数作为起点，避免第一次读数恰好是跳变。"""
        qs = np.array([read() for _ in range(5)], float)
        mid = np.nanmedian(qs, axis=0)
        ok = np.all(np.abs(qs - mid) <= self.cfg.max_reading_jump, axis=1)  # NaN 也算不合格
        if ok.sum() < 3:
            raise SafetyStop("起始关节读数不稳定")
        self.last = np.median(qs[ok], axis=0)
        return self.last.copy()

    def __call__(self, q):
        q = np.asarray(q, float)
        if self.last is None:
            raise RuntimeError("先调用 start()")
        if np.all(np.isfinite(q)) and np.max(np.abs(q - self.last)) <= self.cfg.max_reading_jump:
            self.last, self.bad = q.copy(), 0
            return q
        self.bad += 1
        self.rejected += 1
        if self.bad >= self.cfg.max_bad_readings:
            raise SafetyStop(f"连续 {self.bad} 次关节读数异常")
        return self.last.copy()


class CartesianController:
    def __init__(self, kin: Kinematics, cfg: ControlConfig, q_start):
        self.kin, self.cfg = kin, cfg
        self.q_target = np.array(q_start, float)
        self.lo = kin.limits[:, 0] + cfg.limit_margin
        self.hi = kin.limits[:, 1] - cfg.limit_margin

    def step(self, q_meas, p_des, v_ff, R_des):
        c = self.cfg
        p, R = self.kin.pose(q_meas)
        pos_err = p_des - p
        if np.linalg.norm(pos_err) > c.max_pos_error:
            raise SafetyStop(f"笔尖偏离 {np.linalg.norm(pos_err) * 1000:.1f} mm")
        ori_err = self.kin.task_axes(q_meas) @ rotation_error(R, R_des)

        v = np.concatenate([c.kp_pos * pos_err + v_ff, c.kp_ori * ori_err])
        dq = damped_least_squares(self.kin.reduced_jacobian(q_meas), v, c.damping)
        # 整体按比例降速，不改变运动方向
        dq *= min(1.0, c.max_joint_speed / max(np.max(np.abs(dq)), 1e-12))

        q = self.q_target + dq * c.dt
        q = np.clip(q, q_meas - c.max_lead, q_meas + c.max_lead)
        self.q_target = np.clip(q, self.lo, self.hi)
        return self.q_target.copy()


def solve_ik(kin: Kinematics, p_des, R_des, q_seed, cfg: ControlConfig, tol=1e-4):
    """离线求逆解，只计算、不动手臂。到不了就报错。"""
    q = np.array(q_seed, float)
    lo, hi = kin.limits[:, 0] + cfg.limit_margin, kin.limits[:, 1] - cfg.limit_margin
    for _ in range(500):
        p, R = kin.pose(q)
        e = np.concatenate([p_des - p, kin.task_axes(q) @ rotation_error(R, R_des)])
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 1e-3:
            return q
        step = damped_least_squares(kin.reduced_jacobian(q), e, 0.01)
        q = np.clip(q + step * min(1.0, 0.2 / max(np.max(np.abs(step)), 1e-12)), lo, hi)
    raise SafetyStop(f"到不了 {np.round(p_des, 3)}，剩余误差 {np.linalg.norm(e[:3]) * 1000:.1f} mm")
