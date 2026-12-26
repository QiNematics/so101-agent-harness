"""把合拢前检查接到 Agent 上：排在模型的动作和手臂之间。

原来的检查程序夹空后自己重试。这里不行：重试只能由一个地方决定，否则两边各试各的，次数就乱了。
所以检查只负责“这一次”：看位置、挪准、合拢、判断有没有夹住。没夹住就张开、抬起、回起始姿势，
然后报告原因。要不要再来、重新看球、重新画圈，都由规划器决定（src/agent/retry.py）。
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from agent.interfaces import Joints
from agent.results import Reason

from .grasp_check import guard as g
from .grasp_check.guard import Guard

# 判断“夹着球”时，腕部画面里球的位置每边放宽这么多像素。
# 没有检查的 74 次录像里，22 次夹空全部认得出；但 52 次夹住的有 5 次会被当成夹空，其中 3 次只差几个像素。
# 两种错的代价不同：把夹住当夹空，会松手把球放掉；把夹空当夹住，最后前方相机还会发现。所以放宽。
GRIP_ROOM_PX = 12.0
# 合拢之前，球在腕部画面里的 x 超过它，就是太靠夹爪根部，先挪手再合。录制时最多到 517。
# 有检查的 118 次合拢：模型直接合的 63 次夹住 56 次，检查挪过手的 55 次夹住 54 次。
# 直接合的里面，x 大于 495 的 7 次有 4 次夹空，不到 495 的 56 次有 3 次夹空。次数不多，但多挪一小步的代价也小。
DEEPEST_PX = 495.0
# 检查放弃时，这些说明表示再挪就超出录制过的范围。球不是没夹好，而是到了安全边界，所以要叫人
LIMITS = ("没有录过的地方", "离得太远", "超出录制时的姿势", "会太低")


def _adjusted(link: dict) -> dict:
    return link | {
        "high_px": [min(link["high_px"][0], DEEPEST_PX), link["high_px"][1]],
        "grip_low_px": [v - GRIP_ROOM_PX for v in link["grip_low_px"]],
        "grip_high_px": [v + GRIP_ROOM_PX for v in link["grip_high_px"]],
    }


class GraspCheck(Guard):
    """一次抓取用一个，不重复使用。

    failure：没夹成，手臂已经安全回到起始姿势；（原因，说明）。
    stopped：情况不对，手臂停在原处，要人来看；说明。
    miss：只用于测试。模型准备合拢时，先抬到球的上方再合，所以夹爪里真的没有球；后面全部照常。
          在上方合，而不是在旁边合，是为了不碰到这个球和别的球。
    """

    def __init__(
        self,
        home: Joints,
        restart: Callable[[], None],
        say: Callable[[str], None] = lambda text: None,
        note: Callable[..., None] = lambda name, **facts: None,
        allow: Callable[[str], bool] | None = None,
        miss: bool = False,
    ):
        self.failure: tuple[Reason, str] | None = None
        self.stopped = ""
        self._closed_empty = False
        self._miss, self._missing = miss, False  # 还没做；正在做
        super().__init__(
            look=None, restart=restart, home=np.array([*home, 0.0]),
            say=say, note=note, allow=allow, link=_adjusted(g.LINK),
        )  # fmt: skip

    @property
    def policy_moves(self) -> bool:
        """现在是模型在动手臂，不是检查。"""
        return self.state == "WATCH"

    def _watch(self, planned, now):
        if self._miss and not (self.blend or self.done or self.closing_ticks is not None):
            opened = self.trigger.top
            if replace(self.trigger).update(planned[5]) and g.really_closes(now.coming(), opened):
                self._miss, self._missing = False, True
                self.command = np.r_[planned[:5], opened]
                self._way(self._upward(now.joints[:5], g.OVER_CM), now)
                self.words, self.asked = f"【测试】抬高 {g.OVER_CM:g} cm，在球上方故意夹空", False
                self.say(self.words + "。")
                self._to("UP", why="test: closes above the ball on purpose", spot=now.spot)
                return self.command
        return super()._watch(planned, now)

    def _go_across(self, now):
        if self._missing:  # 已经在球上方了：不横移，直接合
            self._missing = False
            self._to("CLOSE")
            return self.command
        return super()._go_across(now)

    def _judge(self, command, now, by_policy):
        self._closed_empty = True  # 夹住了就不会走到 _home，所以先记下没关系
        return super()._judge(command, now, by_policy)

    def _home(self, _planned, now):
        """和原来一样回起始姿势，但到了就结束，不自己再试。"""
        part = min(self.ticks / g.HOME_TICKS, 1.0)
        smooth = part * part * (3 - 2 * part)
        self.command = self.start + smooth * (self.home - self.start)
        if self.ticks < g.HOME_TICKS + 10:
            return self.command
        if np.abs(now.joints[:5] - self.home[:5]).max() > 8:
            return self._stop("没能回到起始姿势")
        if self._closed_empty:
            reason = Reason.NOT_GRASPED
        elif any(words in self.reason for words in LIMITS):
            reason = Reason.AT_LIMIT
        else:
            reason = Reason.NOT_ALIGNED
        self.failure = reason, self.reason
        return self.command

    def _stop(self, why):
        if self.state != "HOLD":
            self.reason = self.stopped = why
            self._to("HOLD", why=why)
        return self.command
