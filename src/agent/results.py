"""四个工具共用的返回值。

规划器（状态机或大模型）只看 status 和 reason 做决定；detail 是给人看的说明。
"""

from dataclasses import dataclass
from enum import Enum


class Color(str, Enum):
    PINK = "pink"
    BLUE = "blue"
    GREEN = "green"


class Place(str, Enum):
    """相机看到的球的位置。看不清就是 UNKNOWN，不猜。"""

    ON_MAT = "on_mat"
    IN_BOX = "in_box"
    UNKNOWN = "unknown"


Scene = dict[Color, Place]


class Status(str, Enum):
    OK = "ok"  # 做完了，而且检查过
    REJECTED = "rejected"  # 没有执行，手臂没有动
    FAILED = "failed"  # 开始执行了，但没有做成
    UNCERTAIN = "uncertain"  # 做完了，但判断不了结果；不能当作成功


class Reason(str, Enum):
    # 前置条件不满足
    INVALID_ARGUMENT = "invalid_argument"
    BUSY = "busy"
    NOT_AT_HOME = "not_at_home"
    GRIPPER_NOT_EMPTY = "gripper_not_empty"
    ALREADY_IN_BOX = "already_in_box"
    BALL_NOT_SEEN = "ball_not_seen"
    OUT_OF_RANGE = "out_of_range"  # 球在没有录过的位置
    TOO_CLOSE = "too_close"  # 球离另一个球太近
    NOT_PICKABLE = "not_pickable"  # 看得到，但因为别的原因现在不能抓，例如球还在动
    # 动作结束后，根据画面和夹爪判断
    NOT_GRASPED = "not_grasped"
    STUCK = "stuck"  # 模型停在起始姿势附近，没有去夹；下一次会先抬高手臂再开始
    AT_LIMIT = "at_limit"  # 再挪就超出录制过的姿势或高度，没有合拢，手臂已经回来
    NOT_ALIGNED = "not_aligned"  # 合拢前检查一直没对准，没有合拢，手臂已经回来
    DROPPED = "dropped"
    WRONG_BALL = "wrong_ball"
    RESULT_UNCLEAR = "result_unclear"
    # 任何时候
    TIMEOUT = "timeout"
    STOPPED = "stopped"
    HARDWARE_ERROR = "hardware_error"
    SKILL_ERROR = "skill_error"
    CHECK_STOPPED = "check_stopped"  # 合拢前检查发现情况不对，手臂停在原处


@dataclass(frozen=True)
class ToolResult:
    tool: str
    status: Status
    reason: Reason | None = None  # 只有 OK 时为 None
    detail: str = ""
    scene: Scene | None = None  # 最后一次看到的画面
    seconds: float = 0.0

    def to_dict(self) -> dict:
        """只含基本类型，可以直接写日志或交给大模型。"""
        return {
            "tool": self.tool,
            "status": self.status.value,
            "reason": self.reason and self.reason.value,
            "detail": self.detail,
            "scene": self.scene and {c.value: p.value for c, p in self.scene.items()},
            "seconds": round(self.seconds, 2),
        }
