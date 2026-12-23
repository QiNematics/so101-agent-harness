"""一笔画房子的轨迹，点的顺序和原 C++ 脚本相同。"""

from dataclasses import dataclass

import numpy as np

HOUSE = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.5, 1.5],
        [0.0, 1.0],
        [1.0, 0.0],
    ]
)

# 笔竖直向下，夹爪朝向固定不变。第一列是笔的指向。
PEN_DOWN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


@dataclass
class HouseConfig:
    origin_x: float = 0.17  # 房子底边离底座原点的距离 [m]
    center_y: float = 0.0  # 房子左右方向的中心 [m]
    z_paper: float = 0.0  # 纸面高度 [m]
    scale: float = 0.06  # 房子边长 [m]，与原脚本相同
    lift: float = 0.04  # 抬笔高度 [m]
    draw_speed: float = 0.010  # 平均画线速度 [m/s]，原脚本 60 mm 用 6 s
    travel_speed: float = 0.020


def house_points(cfg: HouseConfig) -> np.ndarray:
    """从底座后面往前看，房子是正的：右边是 -y，上方是 +x。"""
    x = cfg.origin_x + HOUSE[:, 1] * cfg.scale
    y = cfg.center_y - (HOUSE[:, 0] - 0.5) * cfg.scale
    return np.column_stack([x, y, np.full(len(HOUSE), cfg.z_paper)])


def smooth(s: float) -> tuple[float, float]:
    """五次曲线 0→1 及其导数，起点和终点的速度、加速度都是零。"""
    return s**3 * (10 - 15 * s + 6 * s * s), 30 * s * s * (1 - s) ** 2


def cartesian_path(cfg: HouseConfig, dt: float):
    """逐步产生 (期望位置, 前馈速度, 是否在画线)：落笔、画房子、抬笔。"""
    pts = house_points(cfg)
    up = np.array([0, 0, cfg.lift])
    legs = [(pts[0] + up, pts[0], cfg.travel_speed, False)]
    legs += [(a, b, cfg.draw_speed, True) for a, b in zip(pts[:-1], pts[1:])]
    legs += [(pts[-1], pts[-1] + up, cfg.travel_speed, False)]
    for a, b, speed, drawing in legs:
        n = max(1, round(np.linalg.norm(b - a) / speed / dt))
        for i in range(1, n + 1):
            s, ds = smooth(i / n)
            yield a + s * (b - a), ds / (n * dt) * (b - a), drawing


def joint_path(q0, q1, max_speed: float, dt: float):
    """关节空间的平滑移动，用于去起点和返回，最快的关节不超过 max_speed。"""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(1, int(np.ceil(1.875 * np.max(np.abs(q1 - q0)) / max_speed / dt)))
    for i in range(1, n + 1):
        yield q0 + smooth(i / n)[0] * (q1 - q0)
