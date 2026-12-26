"""重试规则：一次没收成以后怎么办。想改规则，只需要改这个文件和 my_rule.py。"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from .results import Reason, ToolResult


class Next(str, Enum):
    AGAIN = "again"  # 马上再收同一个球（先回起始姿势，再重新看球、画圈）
    LATER = "later"  # 先收别的球，最后再回来收它
    SKIP = "skip"  # 不收这个球了，继续收别的
    ASK = "ask"  # 停下来叫人


@dataclass(frozen=True)
class RetryRules:
    """Qi 的规则（2026-12-26）：球没被夹起来、但还在训练范围内，就重试，最多三次；
    跑到范围外或到了安全边界，就叫人；看不清也叫人。球贴着别的球，第一版也叫人。
    """

    # 每个球最多试几次，包括第一次：第一次 + 重试三次
    max_tries: int = 4
    # 哪些原因可以自动再试；不在这里的都叫人
    again: frozenset[Reason] = frozenset(
        {
            Reason.NOT_GRASPED,  # 合拢了，里面没有球
            Reason.STUCK,  # 模型没有动起来，下一次换个起点
            Reason.NOT_ALIGNED,  # 一直没对准，没有合拢
            Reason.DROPPED,  # 夹到过，但球又掉在垫子上
            Reason.WRONG_BALL,  # 只在拿错的球本来也要收时有效，否则总是叫人
        }
    )
    # 次数用完以后：Next.ASK 叫人，或 Next.SKIP 继续收别的球
    used_up: Next = Next.ASK
    # 看过画面以后决定不抓，手臂没有动，不算一次。只能是 ASK（叫人）或 LATER（先收别的球，再回来看；连续两轮都不行也会叫人）。
    # “训练范围”是 145 段录制里被夹过的球围成的凸包，每次抓之前都重新检查（~/three_balls/mark/look.py）
    refused: dict[Reason, Next] = field(
        default_factory=lambda: {
            Reason.OUT_OF_RANGE: Next.ASK,
            Reason.TOO_CLOSE: Next.ASK,
            Reason.NOT_PICKABLE: Next.ASK,  # 看不清，或者球还在动
        }
    )


# 安全底线：这些情况总是叫人，上面的设置和 my_rule 都改不了
ALWAYS_ASK = frozenset(
    {
        Reason.STOPPED,
        Reason.HARDWARE_ERROR,
        Reason.SKILL_ERROR,
        Reason.CHECK_STOPPED,
        Reason.AT_LIMIT,
        Reason.GRIPPER_NOT_EMPTY,
        Reason.INVALID_ARGUMENT,
        Reason.BUSY,
    }
)

Rule = Callable[[list[ToolResult]], Next | None]


def decide(history: list[ToolResult], rules: RetryRules, my_rule: Rule | None = None) -> Next:
    """history 是这个球到现在的每一次结果，最后一个是刚刚那次。"""
    last = history[-1]
    if last.reason in ALWAYS_ASK:
        return Next.ASK
    choice = my_rule(history) if my_rule else None
    if not isinstance(choice, Next | None):
        raise TypeError(f"my_rule 要返回 Next 或 None，不是 {choice!r}")
    if choice is None:
        choice = Next.AGAIN if last.reason in rules.again else Next.ASK
    if choice in (Next.AGAIN, Next.LATER) and len(history) >= rules.max_tries:
        return rules.used_up  # 不管是谁决定的，都不能超过次数
    return choice
