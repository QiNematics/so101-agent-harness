"""留给 Qi 写的一小块：自己的重试规则。

每次没收成以后，程序会调用 my_rule(history)。
history 是这个球到现在的每一次结果，最早的在前面，history[-1] 是刚刚那次。每个结果有：
    .reason   原因，例如 Reason.NOT_GRASPED（全部原因在 results.py）
    .detail   给人看的说明
    .seconds  用了几秒
返回 Next.AGAIN（再试）、Next.LATER（先收别的）、Next.SKIP（不收了）或 Next.ASK（叫人）。
返回 None 表示“用 retry.py 里的默认规则”。

可以先写这一条：
    同一个球连续两次都是同样的原因，就先收别的球，最后再回来。
写完运行 scripts/test_without_hardware.sh -k MyRule ，测试会从“跳过”变成“通过”。
写错了也不会越过安全底线：停下、硬件出错、到了安全边界这些情况不会来问这个函数，
总次数也不会超过 retry.py 里的 max_tries。
"""

from .results import Reason, ToolResult  # noqa: F401
from .retry import Next  # noqa: F401


def my_rule(history: list[ToolResult]) -> Next | None:
    return None
