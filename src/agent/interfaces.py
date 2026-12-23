"""工具依赖的三样东西：手臂、相机判断、抓球技能。

这里只写约定，没有实现。测试用假的，真机以后再接；换技能时工具代码不用改。
角度用度，夹爪用 0 到 100，与 LeRobot 相同。
"""

from dataclasses import dataclass
from typing import Protocol

from .results import Color, Scene

Joints = tuple[float, float, float, float, float]  # 底座、肩、肘、腕俯仰、腕旋转


class HardwareFault(Exception):
    """舵机、串口或相机出了问题，或者手臂被顶住。"""


@dataclass(frozen=True)
class ArmState:
    joints: Joints
    holding: bool  # 夹爪里有东西；怎么判断由手臂接口负责


@dataclass(frozen=True)
class Action:
    joints: Joints
    gripper: float | None = None  # None 表示夹爪保持原来的目标


class Arm(Protocol):
    def read(self) -> ArmState:
        """读不到时抛 HardwareFault。"""

    def send(self, action: Action) -> None:
        """发送一个目标。超出限位、突跳或不是有限数的目标必须拒绝，并抛 HardwareFault。"""

    def hold(self) -> None:
        """停在当前位置，扭矩保持。不能关扭矩，否则手臂会掉下来。"""


class Camera(Protocol):
    def look(self) -> Scene:
        """返回三种颜色各自的位置。拍不到画面时抛 HardwareFault。"""


class Motion(Protocol):
    def next(self, state: ArmState) -> Action | None:
        """给出下一个目标；做完时返回 None。必须很快返回，不能在里面等待。"""


class Skill(Protocol):
    def start(self, color: Color) -> Motion:
        """开始抓一种颜色的球。可以是 SmolVLA，也可以是每种颜色一个 ACT。"""
