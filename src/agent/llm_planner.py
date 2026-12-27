"""用大模型做规划器：听懂一句话，决定收哪些球、什么顺序，失败以后先重试还是先收别的。

大模型决定：要收的球（set_goal，一次运行只能定一次）、调用四个工具的顺序、什么时候说完了。
程序决定，大模型改不了：
- 参数对不对；不在目标里的球不许抓。
- 什么情况必须叫人、每个球最多试几次：和固定规则用同一份 retry.py。
- 有没有做完：看最后一次画面，不听大模型自己说。
- 停止以后由人解锁：unlock 不在工具里。
大模型想的时候手臂不动，因为每个工具都做完才返回。
"""

import json
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .llm import Call, Model, Reply, Tool, Turn
from .planner import Report
from .results import Color, Place, Reason, Status, ToolResult
from .retry import Next, RetryRules, decide
from .tools import BallTools

COLORS = [c.value for c in Color]

SYSTEM = """你控制一只桌面机械臂，把垫子上的小球放进盒子。桌上最多有粉（pink）、蓝（blue）、绿（green）各一个球。

做事的顺序：
1. 用 observe 看球在哪里。
2. 用 set_goal 说明这次要收哪些球。只收人要求的球；人让你留下的，不要放进目标。目标定了就不能改。
3. 目标定了以后手臂才能动。每次抓球之前先 go_home，再 pick_and_place，一次抓一个。
4. 结果的 status 不是 ok 时看 reason。可以再试同一个球，也可以先收别的球。
5. 目标里的球都在盒子里以后，用一两句话告诉人做了什么，不要再调用工具。

如果不确定人要收哪些球，就不要调用 set_goal，直接用一句话问人。
如果人要求的事这些工具做不到，就直接说做不到，不要做别的事代替。
发现危险时调用 stop；之后只有人能解锁。"""

TOOLS = [
    Tool("observe", "看一眼三个球在哪里。手臂不动。on_mat 在垫子上，in_box 在盒子里，unknown 看不清。"),
    Tool(
        "set_goal", "说明这次要收哪些球。抓球之前必须先调用，只能成功一次。手臂不动。",
        {"type": "object", "properties": {"collect": {"type": "array", "items": {"type": "string", "enum": COLORS}}},
         "required": ["collect"], "additionalProperties": False},
    ),
    Tool(
        "pick_and_place", "把一个球放进盒子。只试一次。手臂必须先在起始姿势。",
        {"type": "object", "properties": {"color": {"type": "string", "enum": COLORS}}, "required": ["color"], "additionalProperties": False},
    ),
    Tool("go_home", "手臂回到起始姿势。"),
    Tool("stop", "停住并锁定手臂。之后只有人能解锁，所以只在有危险时用。"),
]  # fmt: skip


@dataclass(frozen=True)
class Limits:
    replies: int = 30  # 一次运行最多问大模型几次
    mistakes: int = 3  # 两次抓球之间，用错几次工具就叫人
    wait: float = 60.0  # 秒；一次回答最多等多久


@dataclass
class LlmReport(Report):
    goal: list[Color] = field(default_factory=list)
    said: str = ""  # 大模型最后说的话，只给人看
    replies: int = 0
    tokens_in: int = 0
    tokens_out: int = 0

    @property
    def done(self) -> bool:
        return bool(self.goal) and super().done


class _End(Exception):
    """不能再继续，要叫人。"""


def goal_problem(args: dict) -> str:
    """set_goal 的参数哪里不对；对就返回空字符串。"""
    collect = args.get("collect")
    if set(args) != {"collect"} or not isinstance(collect, list) or not collect:
        return "collect 要是一个列表，里面至少有一个颜色"
    if any(c not in COLORS for c in collect) or len(set(collect)) != len(collect):
        return f"collect 里只能写 {'、'.join(COLORS)}，不能重复"
    return ""


class _Run:
    def __init__(self, tools, model, rules, limits, log, note, confirm):
        self.tools, self.model, self.rules, self.limits = tools, model, rules, limits
        self.log, self.note, self.confirm = log, note, confirm
        self.report = LlmReport({}, dict.fromkeys(Color, 0))
        self.history: dict[Color, list[ToolResult]] = {c: [] for c in Color}
        self.mistakes = 0

    def ask(self, turns: list[Turn]) -> Reply:
        """在另一个线程里等回答，这样人按了停，或者网络断了，这里都不会一直等。"""
        box: queue.Queue = queue.Queue()

        def work():
            try:
                box.put(self.model.reply(SYSTEM, list(turns), TOOLS))
            except Exception as e:
                box.put(e)

        threading.Thread(target=work, daemon=True).start()
        end = time.monotonic() + self.limits.wait
        while True:
            if self.tools.stopped:
                raise _End("已经停下，要由人解锁")
            try:
                answer = box.get(timeout=0.05)
                break
            except queue.Empty:
                if time.monotonic() > end:
                    raise _End(f"大模型 {self.limits.wait:g} 秒没有回答") from None
        if not isinstance(answer, Reply):
            raise _End(f"大模型没有正常回答：{answer!r}")
        self.report.replies += 1
        self.report.tokens_in += answer.tokens_in
        self.report.tokens_out += answer.tokens_out
        self.note({"llm": answer.text, "calls": [[c.name, c.args] for c in answer.calls],
                   "tokens": [answer.tokens_in, answer.tokens_out]})  # fmt: skip
        return answer

    def wrong(self, why: str) -> dict:
        """大模型用错了工具：什么都没有做，把原因告诉它，让它改。"""
        self.mistakes += 1
        self.note({"refused": why})
        if self.mistakes >= self.limits.mistakes:
            raise _End(f"大模型 {self.mistakes} 次用错工具：{why}")
        return {"status": "rejected", "reason": "not_allowed", "detail": why}

    def use(self, call: Call) -> dict:
        """检查一次调用，对了才执行。返回给大模型看的结果。"""
        if call.name not in {t.name for t in TOOLS}:
            return self.wrong(f"没有 {call.name} 这个工具")
        if not isinstance(call.args, dict):
            return self.wrong("参数要是一个对象")
        if call.name == "set_goal":
            return self.set_goal(call.args)
        if call.name == "pick_and_place":
            return self.pick(call.args)
        if call.args:
            return self.wrong(f"{call.name} 没有参数")
        if call.name == "go_home" and not self.report.goal:
            return self.wrong("先用 set_goal 说明要收哪些球；目标定下来之前手臂不动")
        result = self.record({"observe": self.tools.observe, "go_home": self.tools.go_home, "stop": self.tools.stop}[call.name]())
        if call.name == "stop":
            raise _End("大模型调用了 stop，要由人检查以后解锁")
        if result.status is not Status.OK:
            raise _End(f"{call.name} 没有做成：{result.reason.value}，{result.detail}")
        return result.to_dict()  # 不清零：不然每次先 go_home 再选错球，就永远到不了上限

    def set_goal(self, args: dict) -> dict:
        if self.report.goal:
            return self.wrong("目标已经定了，不能改")
        if problem := goal_problem(args):
            return self.wrong(problem)
        goal = [Color(c) for c in args["collect"]]
        if not self.confirm(goal):
            raise _End("人没有同意这个目标")
        self.report.goal, self.mistakes = goal, 0
        return {"status": "ok", "collect": args["collect"]}

    def pick(self, args: dict) -> dict:
        if not self.report.goal:
            return self.wrong("先用 set_goal 说明要收哪些球")
        if set(args) != {"color"} or args["color"] not in [c.value for c in self.report.goal]:
            return self.wrong("color 要是目标里的一个颜色")
        color = Color(args["color"])
        result = self.record(self.tools.pick_and_place(color.value))
        if result.reason is Reason.NOT_AT_HOME:
            return self.wrong(result.detail)
        if result.reason in self.rules.refused:  # 手臂没有动，不算一次尝试
            if self.rules.refused[result.reason] is not Next.LATER:
                raise _End(f"{color.value} 现在不能抓：{result.detail}")
            self.wrong(result.detail)  # 一直选现在不能抓的球，也会到上限
            return result.to_dict()
        self.mistakes = 0
        self.report.tries[color] += 1
        if result.status is Status.OK or result.reason is Reason.ALREADY_IN_BOX:
            self.report.confirmed.add(color)
            return result.to_dict()
        self.history[color].append(result)
        # 能不能再试由 retry.py 决定。可以再试时，再试还是先收别的，由大模型选
        wrong_ball = result.reason is Reason.WRONG_BALL
        if wrong_ball or decide(self.history[color], self.rules) is not Next.AGAIN:
            raise _End(f"收 {color.value} 时：{result.reason.value}，{result.detail}（试了 {len(self.history[color])} 次）")
        return result.to_dict() | {"tries_left": self.rules.max_tries - len(self.history[color])}

    def record(self, result: ToolResult) -> ToolResult:
        self.report.calls.append(result)
        self.log(result)
        return result

    def talk(self, order: str) -> None:
        turns = [Turn(user=order)]
        for _ in range(self.limits.replies):
            reply = self.ask(turns)
            if not reply.calls:
                self.report.said = reply.text
                return
            results, failed = [], False
            for call in reply.calls:
                if failed:  # 前一个没有做成，后面的是按做成了想的，不能照做
                    results.append((call.id, {"status": "rejected", "reason": "skipped", "detail": "前一个调用没有成功，这个没有执行"}))
                    continue
                result = self.use(call)
                failed = result["status"] != "ok"
                results.append((call.id, result))
            turns += [Turn(reply=reply), Turn(results=tuple(results))]
        raise _End(f"问了大模型 {self.limits.replies} 次还没有做完")

    def finish(self) -> LlmReport:
        """和固定规则一样收尾：没事就回起始姿势，再看最后一眼。"""
        r = self.report
        if not r.help and any(c.tool != "observe" for c in r.calls):
            home = self.record(self.tools.go_home())
            if home.status is not Status.OK:
                r.help = f"回不了起始姿势：{home.reason.value}，{home.detail}"
        r.tries = {c: r.tries[c] for c in r.goal}
        r.places = dict.fromkeys(r.goal, Place.UNKNOWN)
        seen = self.record(self.tools.observe())
        if seen.status is Status.OK:
            r.places = {c: seen.scene[c] for c in r.goal}
        if not r.help and not r.goal:
            r.help = r.said or "大模型没有说明要收哪些球"
        elif not r.help and (left := [c.value for c in r.goal if r.places[c] is Place.ON_MAT]):
            r.help = f"大模型说完了，但 {'、'.join(left)} 还在垫子上"
        return r


def follow(
    order: str,
    tools: BallTools,
    model: Model,
    rules: RetryRules = RetryRules(),
    limits: Limits = Limits(),
    log: Callable[[ToolResult], None] = lambda result: None,
    note: Callable[[dict], None] = lambda row: None,
    confirm: Callable[[list[Color]], bool] = lambda goal: True,
) -> LlmReport:
    """照人说的一句话 order 去做。confirm 在定目标时问人同不同意；真机上必须接上。"""
    run = _Run(tools, model, rules, limits, log, note, confirm)
    try:
        run.talk(order)
    except _End as end:
        run.report.help = str(end)
    return run.finish()


def as_text(result: dict) -> str:
    """工具结果变成一段文字，各家的类都可以用。"""
    return json.dumps(result, ensure_ascii=False)
