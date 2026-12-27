"""在真机上收球：看 -> 抓 -> 检查 -> 重试，直到要收的球都在盒子里。用 run_agent.sh 启动。

顺序：加载模型 -> 开相机看桌面 -> 人按 Enter -> 连接手臂并上力 -> 自动收球 -> 回起始姿势 -> 松力。
主线程只管键盘和信号，手臂由另一个线程控制，所以任何时候都能停。
重试规则在 src/agent/retry.py 和 my_rule.py。
加上 --order "一句话"，就由大模型决定收哪些球、什么顺序；它定的目标先由人确认，手臂才动。
"""

import argparse
import json
import logging
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent.claude_cli import ClaudeCli  # noqa: E402
from agent.interfaces import HardwareFault  # noqa: E402
from agent.llm_planner import follow  # noqa: E402
from agent.planner import Report, put_away  # noqa: E402
from agent.results import Color, Place, Reason, Status, ToolResult  # noqa: E402
from agent.retry import RetryRules  # noqa: E402
from agent.tools import BallTools, Config  # noqa: E402
from perception.balls import FrontCamera, analyse, box_moved  # noqa: E402
from robot.checked_grasp import GraspCheck  # noqa: E402
from robot.marked_act import ActEngine, MarkedAct, use_mark_code  # noqa: E402
from robot.so101 import JOINTS, So101Arm, bgr_grabber, fresh_frames  # noqa: E402

THREE_BALLS = Path.home() / "three_balls"
NAMES = {Color.PINK: "粉球", Color.BLUE: "蓝球", Color.GREEN: "绿球"}
WORDS = {"粉": Color.PINK, "蓝": Color.BLUE, "绿": Color.GREEN} | {c.value: c for c in Color}
PLACES = {Place.ON_MAT: "在垫子上", Place.IN_BOX: "在盒子里", Place.UNKNOWN: "看不清"}
TOOLS = {"observe": "看", "pick_and_place": "抓", "go_home": "回起始姿势", "stop": "停"}
# 145 集开始时每个关节的范围，两边各放宽 5 度；与 run_marked.py 相同
REST = {
    "shoulder_pan": (-14, 7), "shoulder_lift": (-16, 47), "elbow_flex": (-28, 63),
    "wrist_flex": (32, 85), "wrist_roll": (-101, -79), "gripper": (-4, 12),
}  # fmt: skip


class Refuse(Exception):
    """不能开始。手臂没有动过。"""


class Closed(Exception):
    """终端关了，问不到人。"""


def say(text: str) -> None:
    try:
        print(text, flush=True)
    except OSError:
        pass  # 终端已经关了，手臂仍要照常处理


class Person:
    """键盘和 Ctrl+C。只在主线程用。"""

    def __init__(self):
        self.interrupts, self.ended, self._buffer = 0, False, b""
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, self._on_signal)

    def _on_signal(self, number, _frame) -> None:
        self.interrupts += 1
        if number != signal.SIGINT:
            self.ended = True

    def line(self, wait: float = 0.1) -> str | None:
        """读一行；没有就返回 None。"""
        if self.ended:
            time.sleep(wait)
            return None
        if b"\n" not in self._buffer and select.select([0], [], [], wait)[0]:
            chunk = os.read(0, 4096)
            self.ended = not chunk
            self._buffer += chunk
        if b"\n" not in self._buffer:
            return None
        text, self._buffer = self._buffer.split(b"\n", 1)
        return text.decode(errors="replace").strip()

    def ask(self, prompt: str) -> str:
        """提问前先丢掉多按的键，免得它们被当成确认。Ctrl+C 返回“q”。"""
        while self.line(0) is not None:
            pass
        before = self.interrupts
        say(prompt)
        while not self.ended:
            if self.interrupts > before:
                return "q"
            if (text := self.line()) is not None:
                return text.lower()
        raise Closed


class StepGate:
    """--step：检查要挪手之前，停在原处等人按 Enter。

    按 Enter 平时是“停下”，这里只有等够 0.5 秒以后才算“放行”，免得想停的那一下反而让它动。
    """

    def __init__(self):
        self._since: float | None = None  # 从什么时候开始等
        self._go = threading.Event()

    def allow(self, words: str, question: str = "") -> bool:
        """手臂线程每一拍来问一次。"""
        if self._since is None:
            self._go.clear()
            self._since = time.monotonic()
            say(question or f"  按 Enter 走这一步（{words}）。不对就按 Ctrl+C，手臂停在原处。")
            return False
        if not self._go.is_set():
            return False
        self._since = None
        return True

    def press(self) -> bool:
        """主线程收到 Enter。返回它是不是放行；不是就应该停下。"""
        since = self._since
        if since is None or self._go.is_set() or time.monotonic() - since < 0.5:
            return False
        self._go.set()
        return True


class Window:
    """用标球程序的小窗口显示图片。打不开也不影响运行，图片都在记录里。"""

    def __init__(self, folder: Path, viewer: Path):
        self.image, self.title, self.viewer = folder / "看这里.png", folder / "看这里.txt", viewer
        self.process = None

    def show(self, rgb: np.ndarray, title: str) -> None:
        self.title.write_text(title)
        new = self.image.with_suffix(".new.png")
        cv2.imencode(".png", rgb[..., ::-1])[1].tofile(new)
        os.replace(new, self.image)
        if self.process is None:
            self.process = subprocess.Popen(
                [sys.executable, str(self.viewer), str(self.image), str(self.title)],
                start_new_session=True, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )  # fmt: skip

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()


def build_robot():
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    def camera(variable):
        path = Path(os.environ[variable])
        return OpenCVCameraConfig(index_or_path=path, width=640, height=480, fps=30, fourcc="MJPG")

    robot = SO101Follower(
        SO101FollowerConfig(
            port=os.environ["FOLLOWER_PORT"],
            id=os.environ["FOLLOWER_ID"],
            cameras={"wrist": camera("WRIST_CAM"), "front": camera("FRONT_CAM")},
            max_relative_target={j: 100.0 if j == "gripper" else 15.0 for j in JOINTS},
        )
    )

    def not_calibrated():
        raise Refuse("手臂里的校准和校准文件不一致。没有改动校准，请先告诉 Claude。")

    robot.calibrate = not_calibrated  # 这个程序绝不重新校准
    return robot


def open_cameras(robot) -> None:
    for name, camera in robot.cameras.items():
        try:
            camera.connect()
        except Exception as e:
            raise Refuse(f"打不开 {name} 相机。请检查线，并关掉其他用相机的窗口。（{e}）") from e
        camera.connect = lambda *_, **__: None  # 已经打开，robot.connect() 里不要再开一次


def look_at_table(robot, colors: list[Color], window: Window) -> bool:
    """看一眼桌面，告诉人看到了什么。返回有没有能抓的球。手臂没有连接。"""
    from look import FRAMES, examine

    frames = fresh_frames(robot.cameras["front"], FRAMES)
    fresh_frames(robot.cameras["wrist"], 2)
    seen = analyse(frames[-1][..., ::-1].copy())
    ready, shown, lines = False, frames[-1].copy(), []
    for color in colors:
        place, note = seen.scene[color], ""
        if place is not Place.IN_BOX:
            look = examine(frames, color.value)
            ready |= look.problem is None
            note = f"，现在不能抓：{look.problem}" if look.problem else "，可以抓"
        lines.append(f"  {NAMES[color]}：{PLACES[place]}{note}")
        if color in seen.centers:
            x, y = map(round, seen.centers[color])
            tone = (255, 220, 0) if place is Place.ON_MAT else (255, 255, 255)
            cv2.circle(shown, (x, y), 34, tone, 3)
    if seen.box is not None:
        cv2.polylines(shown, [seen.box], True, (255, 220, 0), 2)
    if moved := box_moved(seen.box):
        lines.append(f"  注意：{moved}。相机或盒子可能动过，最好先摆回去")
    else:
        lines.append("  盒子：在录制时的位置")
    say("看到：\n" + "\n".join(lines))
    window.show(shown, ("注意：盒子的位置和录制时不同。" if moved else "") + "黄圈：垫子上的球；白圈：盒子里的球")
    return ready


class Log:
    """每次工具调用写一行 log.jsonl，同时用中文告诉人。"""

    def __init__(self, folder: Path):
        self.file = open(folder / "log.jsonl", "a", encoding="utf-8")

    def __call__(self, result: ToolResult) -> None:
        self.write(result.to_dict())
        text = f"[{TOOLS[result.tool]}] "
        text += "好了" if result.status is Status.OK else f"{result.status.value}：{result.reason.value}"
        text += f"，{result.detail}" if result.detail else ""
        if result.scene:
            text += "（" + "，".join(f"{NAMES[c]}{PLACES[p]}" for c, p in result.scene.items()) + "）"
        say(f"{text}  {result.seconds:.1f} 秒")

    def write(self, row: dict) -> None:
        self.file.write(json.dumps({"time": round(time.time(), 2), **row}, ensure_ascii=False) + "\n")
        self.file.flush()


def summary(report: Report, colors: list[Color]) -> str:
    lines = []
    for c in colors:
        text = PLACES[report.places[c]]
        if report.places[c] is Place.UNKNOWN and c in report.confirmed:
            text = "最后一张画面看不清，但放进去时确认过在盒子里，可能被别的球挡住了"
        lines.append(f"  {NAMES[c]}：{text}，试了 {report.tries[c]} 次")
    head = "三个球都收好了。" if report.done and len(colors) == 3 else "收好了。" if report.done else "结束了。"
    return "\n".join([head, *lines, *([f"需要你处理：{report.help}"] if report.help else [])])


def supervise(tools: BallTools, colors, rules: RetryRules, log: Log, person: Person, gate: StepGate | None = None, plan=None):
    """在另一个线程里收球，同时等人按 Enter。返回（报告，是不是被人停下的，手臂线程有没有退出）。"""
    box: dict = {}

    def work():
        try:
            box["report"] = plan() if plan else put_away(tools, colors, rules, log)
        except BaseException as e:  # 工具不该抛异常；真的抛了，也要停住并告诉人
            box["error"] = e

    worker = threading.Thread(target=work, daemon=True)
    before = person.interrupts
    worker.start()
    stopped = False
    while worker.is_alive():
        line = person.line(0.05)
        if person.interrupts == before and not person.ended:
            if line is None or line == "" and gate and gate.press():
                continue
        stopped = True
        result = tools.stop()
        log(result)
        worker.join(timeout=5)
        if worker.is_alive() or result.status is not Status.OK:
            return box.get("report"), stopped, not worker.is_alive()
        break
    worker.join()
    if "error" in box:
        log(tools.stop())
        say(f"程序出错：{box['error']!r}")
        log.write({"error": repr(box["error"])})
    return box.get("report"), stopped, True


def by_model(order: str, tools: BallTools, model, rules: RetryRules, log: Log, gate: StepGate):
    """让大模型照一句话去做。它说的每句话都给人看，也写进记录。"""

    def confirm(goal: list[Color]) -> bool:
        left = "、".join(NAMES[c] for c in Color if c not in goal) or "没有"
        question = (
            f"\n大模型听到的是：{order}\n它要收：{'、'.join(NAMES[c] for c in goal)}。留下不碰：{left}。\n"
            "  对就按 Enter，手臂开始动。不对就按 Ctrl+C。"
        )
        while not gate.allow("", question):
            if tools.stopped:
                return False
            time.sleep(0.05)
        return True

    def note(row: dict) -> None:
        log.write(row)
        if row.get("llm"):
            say(f"  大模型：{row['llm']}")
        if row.get("refused"):
            say(f"  程序没有照做：{row['refused']}")

    return follow(order, tools, model, rules, log=log, note=note, confirm=confirm)


def near(pose, home, tolerance: float) -> bool:
    return max(abs(a - b) for a, b in zip(pose, home, strict=True)) <= tolerance


def finish(robot, arm: So101Arm, tools: BallTools, home, log: Log, person: Person) -> None:
    """让手臂安全地松力。只有回到起始姿势，或者人说已经扶住了，才松力。"""
    while True:
        try:
            if near(arm.pose(), home, tools.config.home_tolerance):
                break
            where = "手臂不在起始姿势，扭矩还在。"
        except HardwareFault as e:
            where = f"{e}。手臂可能还有力，也可能没有，请先扶住它。"
        try:
            answer = person.ask(
                f"\n{where}请看一下手臂、夹爪和盒子。\n"
                "  按 Enter：先抬高，再慢慢回起始姿势\n"
                "  输入 松：在原处松力，手臂会落下，必须先扶住"
            )
        except Closed:
            # 问不到人。原地松力会掉下来，自己动又可能撞到东西，所以留着扭矩退出
            robot.config.disable_torque_on_disconnect = False
            log.write({"end": "终端关闭，手臂停在原处，扭矩保持"})
            break
        if answer == "松":
            break
        if answer == "":
            tools.unlock()
            log(tools.go_home())
    log.write({"release": release(robot)})


def main(make_engine=ActEngine, make_robot=build_robot, make_model=ClaudeCli) -> int:
    parser = argparse.ArgumentParser(description="收球 Agent（真机）")
    parser.add_argument("colors", nargs="*", help="粉 蓝 绿，按这个顺序收；不写就是三个都收")
    parser.add_argument("--order", help="用一句话说要做什么，由大模型（Claude Opus 5.6）来安排")
    parser.add_argument("--tries", type=int, default=RetryRules.max_tries, help="每个球最多试几次")
    parser.add_argument("--model", default="act_marked_v2", help="~/three_balls/train 里的模型")
    parser.add_argument("--checkpoint", type=int, default=100000)
    parser.add_argument("--no-check", action="store_true", help="不用合拢前检查，只用于对照")
    parser.add_argument("--step", action="store_true", help="检查每次挪手之前都等人按 Enter")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mark", type=Path, default=THREE_BALLS / "mark", help="标球程序的文件夹")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/agent_runs")
    parser.add_argument("--look", action="store_true", help="只看画面，不连接手臂")
    parser.add_argument("--miss-first", action="store_true", help="只用于测试：第一次故意夹空，看能不能自己重试")
    args = parser.parse_args()
    if unknown := [w for w in args.colors if w not in WORDS]:
        parser.error(f"没有这个颜色：{'、'.join(unknown)}")
    if args.tries < 1:
        parser.error("--tries 至少是 1")
    if args.step and args.no_check:
        parser.error("--step 是给合拢前检查用的，不能和 --no-check 一起用")
    if args.miss_first and (not args.step or args.tries < 2 or len(set(args.colors)) != 1):
        parser.error("--miss-first 只用于测试：要写明一个颜色，加上 --step，而且 --tries 至少是 2")
    if args.order is not None and (args.colors or args.miss_first or args.look or not args.order.strip()):
        parser.error("--order 后面要写一句话，而且不能和颜色、--miss-first、--look 一起用")
    rules = RetryRules(max_tries=args.tries)
    misses = [True] if args.miss_first else []  # 只有第一次抓取故意夹空
    gate = StepGate() if args.step or args.order else None  # 要等人放行时用
    step = gate if args.step else None
    colors = list(dict.fromkeys(WORDS[w] for w in args.colors)) or list(Color)

    use_mark_code(args.mark)
    from tries import Recorder

    logging.basicConfig(level=logging.WARNING)
    folder = args.output / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    person, robot = Person(), make_robot()
    window, recorder, arm, connected = Window(folder, args.mark / "viewer.py"), None, None, False
    log = Log(folder)
    log.write({"start": [c.value for c in colors], "tries": args.tries, "model": args.model,
               "order": args.order, "checkpoint": args.checkpoint, "check": not args.no_check, "step": args.step,
               "test_miss_first": args.miss_first})  # fmt: skip
    try:
        if args.order:
            model = make_model()
            try:
                model.check_login()
            except (PermissionError, OSError, subprocess.SubprocessError) as e:
                raise Refuse(f"大模型用不了：{e}") from e
        if not args.look:
            say(f"正在加载模型 {args.model} {args.checkpoint}…")
            steps = f"checkpoints/{args.checkpoint:06d}/pretrained_model"
            engine = make_engine(THREE_BALLS / "train" / args.model / steps, robot, args.device)
            engine.warm_up()
        say("正在打开相机（手臂还没有连接）…")
        open_cameras(robot)
        while True:
            ready = look_at_table(robot, colors, window)
            if args.look:
                person.ask("只看画面，手臂没有连接。看完按 Enter 结束。")
                return 0
            if ready:
                how = "检查每次挪手之前等你按 Enter" if step else "中间不再询问"
                goal = f"要收：{'、'.join(NAMES[c] for c in colors)}"
                if args.order:
                    goal, how = f"指令：{args.order}", "大模型先说要收哪些球，你确认以后手臂才动" + ("；" + how if step else "")
                stop = "运行时按 Ctrl+C，手臂就停在原处。没让你按的时候按了 Enter，也会停。" if gate else (  # 等确认时按 Enter 是放行
                    "运行时按 Enter 或 Ctrl+C，手臂就停在原处。")  # fmt: skip
                if args.miss_first:
                    say("\n【测试】第一次会在球的上方故意夹空，看程序能不能认出来、再夹一次。这次不能算成绩。")
                answer = person.ask(
                    f"\n{goal}，每个最多试 {args.tries} 次，{how}。\n"
                    "确认：手臂在起始姿势，周围没有手和杂物，手够得到电源开关。\n"
                    f"按 Enter：手臂上力{'，先不动' if args.order else '并开始动'}。输入 r：重新看。输入 q：结束。\n" + stop
                )
            else:
                answer = person.ask("现在没有能抓的球。调整后输入 r 重新看，输入 q 结束。")
            if answer == "q":
                say("已经结束。手臂没有连接。")
                return 0
            if ready and answer == "":
                break

        say("正在连接手臂，它马上会上力…")
        connected = True  # connect() 中途失败时，力可能已经上了，也要走断开
        robot.connect()
        recorder = Recorder(folder, 30)
        arm = So101Arm(
            robot, lambda o: recorder.add(o["front"], o["wrist"], [o[f"{j}.pos"] for j in JOINTS])
        )
        state = arm.read()
        pose = dict(zip(JOINTS, arm.history[-1][1], strict=True))
        off = [f"{j} {pose[j]:.0f}（应在 {a} 到 {b}）" for j, (a, b) in REST.items() if not a <= pose[j] <= b]
        if off:
            raise Refuse("手臂不在录制时的起始姿势：" + "，".join(off) + "。请摆好再来。")
        home = state.joints  # 回到它原来自己躺着的地方，最后松力时才不会掉

        def on_look(color, rgb, model):
            """rgb 是给人看的，model 是模型看到的：灰色，画了圈，盒子里已有的球抹掉了。"""
            window.show(rgb, f"正在抓{NAMES[color]}")
            name = f"{time.strftime('%H%M%S')}_{color.value}"
            for end, image in (("", rgb), ("_model", model)):
                cv2.imencode(".png", image[..., ::-1])[1].tofile(folder / f"{name}{end}.png")

        def note(name, **facts):
            plain = {k: np.round(np.asarray(v, float), 2).tolist() if isinstance(v, np.ndarray | tuple) else v
                     for k, v in facts.items()}  # fmt: skip
            log.write({"check": name, **plain})

        def make_check(home, restart):
            """每次抓取一个新的合拢前检查。"""
            return GraspCheck(home, restart, lambda t: say(f"  检查：{t}"), note, step and step.allow, bool(misses and misses.pop()))

        front = robot.cameras["front"]
        tools = BallTools(
            arm,
            FrontCamera(bgr_grabber(front)),
            MarkedAct(arm, front, engine, home, on_look, None if args.no_check else make_check),
            # 舵机在重力下会比目标低 4 到 6 度，所以 5 度不够
            # 录制最长 45 秒；检查修正位置最多再加约 20 秒，没夹住回来约 5 秒。--step 要等人，所以 10 分钟
            Config(home=home, home_tolerance=8.0, home_gripper=0.0,
                   pick_timeout=600.0 if step else 60.0 if args.no_check else 90.0),
        )
        plan = (lambda: by_model(args.order, tools, model, rules, log, gate)) if args.order else None
        report, stopped, alone = supervise(tools, colors, rules, log, person, gate, plan)
        if not alone:
            say("手臂的线程没有退出，不能再安全地控制它。请扶住手臂，然后断电。")
            log.write({"end": "线程没有退出"})
            recorder.close()
            os._exit(2)  # 不能断开：另一个线程可能还在用串口
        if report:
            say("\n" + summary(report, report.goal if args.order else colors))
            if args.order:
                if report.said and report.said != report.help:
                    say(f"大模型说：{report.said}")
                log.write({"goal": [c.value for c in report.goal], "said": report.said, "replies": report.replies,
                           "tokens": [report.tokens_in, report.tokens_out]})  # fmt: skip
            if args.miss_first:
                say("【测试】第一次是故意夹空的，这次不能算成绩。")
            log.write({"places": {c.value: p.value for c, p in report.places.items()},
                       "tries": {c.value: n for c, n in report.tries.items()},
                       "confirmed": [c.value for c in report.confirmed],
                       "help": report.help, "stopped": stopped, "done": report.done})  # fmt: skip
        finish(robot, arm, tools, home, log, person)
        connected = False
        return 0 if report and report.done else 1
    except Closed:
        return 1
    except (Refuse, HardwareFault) as e:
        say(f"不能开始：{e}")
        return 1
    finally:
        if connected:
            # 到这里时手臂还没有离开起始姿势，或者 finish() 自己失败了
            leave(robot, arm, person)
        for camera in robot.cameras.values():
            if camera.is_connected:
                camera.disconnect()
        if recorder:
            recorder.close()
            times, now, goal = zip(*arm.history) if arm.history else ((), (), ())
            np.savez(folder / "targets.npz", time=times, joints=now, targets=goal)
            say(f"记录在：{folder}")
        window.close()


def leave(robot, arm, person: Person) -> None:
    """异常路径上的断开。没有动过就直接松力，动过就先让人扶住。"""
    if not robot.bus.is_connected:
        return
    if arm is not None and arm.target is not None:
        try:
            person.ask("程序出错，手臂停在原处。请扶住手臂，然后按 Enter 松力。")
        except Closed:
            robot.config.disable_torque_on_disconnect = False
    release(robot)


def release(robot) -> str:
    """松力并关串口，返回发生了什么。相机由 main() 关。"""
    off = robot.config.disable_torque_on_disconnect
    try:
        robot.bus.disconnect(off)
        text = "手臂已经松力并断开。" if off else "手臂停在原处，还有力。先扶住它再断电。"
    except Exception as e:
        text = f"松力的指令没有发出去，手臂可能还有力。扶住它再断电。（{e}）"
    say(text)
    return text


if __name__ == "__main__":
    sys.exit(main())
