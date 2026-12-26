"""把真的 SO-101 和前方相机接到 agent.interfaces 上。

这里不导入 LeRobot：robot 从外面传进来，所以测试可以用假的。
"""

import math
import time
from collections.abc import Callable

import numpy as np

from agent.interfaces import Action, ArmState, HardwareFault, Joints

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
KEYS = tuple(f"{j}.pos" for j in JOINTS)
FRAME_WAIT_MS = 1000


class Grip:
    """夹爪里有没有东西：命令它合上，它却合不拢，而且持续了一会儿。

    空夹爪合到底读数约 1.5。夹着球时读数约 3 到 5，命令约 0。
    """

    CLOSED = 1.5  # 空夹爪合到底的读数
    GAP = 1.0  # 读数比命令大这么多，才算被东西挡住
    TICKS = 15  # 0.5 秒；夹爪正在合拢时读数也会落后，所以要等

    def __init__(self):
        self.count = 0

    def update(self, reading: float, command: float) -> bool:
        blocked = reading - max(command, self.CLOSED) > self.GAP
        self.count = self.count + 1 if blocked else 0
        return self.count >= self.TICKS


class So101Arm:
    """agent.interfaces.Arm 的实现。robot 是已经连接好的 LeRobot SO101Follower。"""

    MAX_LAG = 12.0  # 度；停住时，目标比实际位置领先超过它，就改成停在实际位置

    def __init__(self, robot, on_read: Callable[[dict], None] = lambda observation: None):
        self.robot, self.on_read = robot, on_read
        self.latest: dict | None = None  # 最近一次的完整读数，含两张画面，给技能用
        self.target: list[float] | None = None  # 最近一次真正发出去的 6 个目标
        self.history: list[tuple] = []  # (时间, 6 个读数, 6 个目标)，事后分析用
        self._grip = Grip()

    def read(self) -> ArmState:
        try:
            observation = self.robot.get_observation()
        except Exception as e:
            raise HardwareFault(f"读不到手臂或相机：{e}") from e
        now = [float(observation[k]) for k in KEYS]
        if not all(map(math.isfinite, now)):
            raise HardwareFault(f"关节读数不是有限数：{now}")
        self.latest = observation
        self.history.append((time.time(), now, self.target or now))
        self.on_read(observation)
        command = self.target[5] if self.target else now[5]
        return ArmState(tuple(now[:5]), self._grip.update(now[5], command))

    def send(self, action: Action) -> None:
        if action.gripper is not None:
            gripper = action.gripper
        elif self.target is not None:
            gripper = self.target[5]
        else:
            gripper = self._present()[5]
        self._send([*action.joints, gripper])

    def hold(self) -> None:
        now = self._present()
        if self.target is None:
            return  # 从来没有让它动过
        if max(abs(a - b) for a, b in zip(now[:5], self.target[:5], strict=True)) > self.MAX_LAG:
            self._send([*now[:5], self.target[5]])  # 夹爪的目标不变，免得球掉下来

    def load(self) -> np.ndarray:
        """五个手臂关节的负载，百分比。只读。合拢前检查用它发现碰到了东西。"""
        return self._five("Present_Load") / 10

    def health(self) -> dict:
        """五个手臂关节的电压（V）和温度（°C）。只读。"""
        return {
            "volts": (self._five("Present_Voltage") / 10).tolist(),
            "warm": self._five("Present_Temperature").tolist(),
        }

    def _five(self, name: str) -> np.ndarray:
        try:
            values = self.robot.bus.sync_read(name, list(JOINTS[:5]), normalize=False, num_retry=1)
        except Exception as e:
            raise HardwareFault(f"读不到舵机：{e}") from e
        return np.array([values[j] for j in JOINTS[:5]], float)

    def pose(self) -> Joints:
        return tuple(self._present()[:5])

    def _present(self) -> list[float]:
        """只读舵机，不读相机：相机掉线时，手臂也要能停住。"""
        try:
            now = self.robot.bus.sync_read("Present_Position", num_retry=2)
        except Exception as e:
            raise HardwareFault(f"读不到舵机：{e}") from e
        return [float(now[j]) for j in JOINTS]

    def _send(self, goal: list[float]) -> None:
        goal = [float(v) for v in goal]
        if len(goal) != len(KEYS) or not all(map(math.isfinite, goal)):
            raise HardwareFault(f"目标不对，没有发送：{goal}")
        try:
            # LeRobot 会按 max_relative_target 限幅，返回真正发出去的目标
            sent = self.robot.send_action(dict(zip(KEYS, goal, strict=True)))
        except Exception as e:
            raise HardwareFault(f"目标没有发出去：{e}") from e
        self.target = [float(sent[k]) for k in KEYS]


def fresh_frames(camera, count: int) -> list[np.ndarray]:
    """连续 count 张新画面（RGB）。camera 是已经打开的 LeRobot 相机。"""
    try:
        camera.async_read(timeout_ms=FRAME_WAIT_MS)  # 可能是之前存下的，不用
        return [camera.async_read(timeout_ms=FRAME_WAIT_MS) for _ in range(count)]
    except Exception as e:
        raise HardwareFault(f"相机没有新画面，请检查它的线：{e}") from e


def bgr_grabber(camera) -> Callable[[], np.ndarray]:
    """给 perception.balls.FrontCamera 用：LeRobot 的画面是 RGB，看球用 BGR。"""
    return lambda: fresh_frames(camera, 1)[0][..., ::-1].copy()
