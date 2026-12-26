"""不带大模型的规划器：按顺序收指定颜色的球，失败就重试，处理不了就请人。

它只调用工具，不直接碰手臂。每次尝试前先回家，再由 pick_and_place 自己重新看画面，
所以中途终止后重新运行，也不会再抓已经收好的球。
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .my_rule import my_rule as qi_rule
from .results import Color, Place, Reason, Status, ToolResult
from .retry import Next, RetryRules, Rule, decide
from .tools import BallTools


@dataclass
class Report:
    places: dict[Color, Place]  # 每个要收的球最后在哪里，只以最后一次画面为准
    tries: dict[Color, int]
    help: str = ""  # 不为空表示提前停下，或者有球要人先挪一下
    calls: list[ToolResult] = field(default_factory=list)
    # 这次运行里亲眼看到过在盒子里的球。后放的球可能压住先放的，最后一张画面就看不清了
    confirmed: set[Color] = field(default_factory=set)

    @property
    def done(self) -> bool:
        return not self.help and all(p is Place.IN_BOX for p in self.places.values())


def put_away(
    tools: BallTools,
    colors: Iterable[Color],
    rules: RetryRules = RetryRules(),
    log: Callable[[ToolResult], None] = lambda result: None,
    my_rule: Rule | None = qi_rule,
) -> Report:
    """要不要重试由 retry.py 决定。RetryRules(max_tries=1) 就是不重试的固定顺序，用来做对照。"""
    colors = list(colors)
    history: dict[Color, list[ToolResult]] = {c: [] for c in colors}
    report = Report({c: Place.UNKNOWN for c in colors}, {c: 0 for c in colors})

    def call(result: ToolResult) -> ToolResult:
        report.calls.append(result)
        log(result)
        return result

    def home() -> bool:
        result = call(tools.go_home())
        if result.status is not Status.OK:
            report.help = f"回不了起始姿势：{result.reason.value}，{result.detail}"
        return not report.help

    def collect(color: Color) -> str | Next:
        """收一个球。返回空字符串表示处理完了；Next.LATER 表示试过，最后再来；其他是现在不能抓的原因。"""
        while home():
            result = call(tools.pick_and_place(color.value))
            if result.reason in rules.refused:  # 手臂没有动，不算一次尝试
                if rules.refused[result.reason] is Next.LATER:
                    return result.detail
                report.help = f"{color.value} 现在不能抓：{result.detail}"
                return ""
            report.tries[color] += 1
            if result.status is Status.OK or result.reason is Reason.ALREADY_IN_BOX:
                report.confirmed.add(color)
                return ""
            history[color].append(result)
            try:
                step = decide(history[color], rules, my_rule)
            except Exception as e:  # my_rule 写错了，不能因此乱动
                report.help = f"重试规则 my_rule.py 出错：{e!r}"
                return ""
            if result.reason is Reason.WRONG_BALL and any(
                p is Place.IN_BOX and c not in colors for c, p in result.scene.items()
            ):
                step = Next.ASK  # 拿了没让它收的球
            if step is Next.LATER:
                return step
            if step is Next.SKIP:
                return ""
            if step is Next.ASK:
                report.help = f"收 {color.value} 时：{result.reason.value}，{result.detail}"
                if len(history[color]) > 1:
                    report.help += f"（试了 {len(history[color])} 次）"
                return ""
        return ""

    waiting, idle, stuck = colors, 0, ""
    while waiting and not report.help and not stuck:
        blocked = {}  # 现在不能抓的球。收走别的球以后，原因可能就没有了，所以排到后面
        later = []  # 试过，规则说最后再来的球
        for color in waiting:
            why = collect(color)
            if why is Next.LATER:
                later.append(color)
            elif why:
                blocked[color] = why
            if report.help:
                break
        idle = idle + 1 if len(blocked) == len(waiting) else 0
        if idle == 2:  # 连续两轮都没有进展，要人来挪一下
            stuck = "；".join(f"{c.value} 现在不能抓：{why}" for c, why in blocked.items())
        waiting = [c for c in waiting if c in blocked or c in later]
    if not report.help:
        home()
    report.help = report.help or stuck
    seen = call(tools.observe())  # 手臂不动，所以请人之前也可以看
    if seen.status is Status.OK:
        report.places = {c: seen.scene[c] for c in colors}
    return report
