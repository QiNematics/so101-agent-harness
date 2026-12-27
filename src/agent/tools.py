"""规划器能用的四个工具：observe、pick_and_place、go_home、stop。

每个工具都返回 ToolResult，不向外抛硬件或技能的异常。
status 为 REJECTED 时，手臂一定没有动过。
"""

import threading
import time
from dataclasses import dataclass

from .interfaces import Action, Arm, ArmState, Camera, HardwareFault, Joints, Motion, Skill, SkillRefused, SkillStopped
from .results import Color, Place, Reason, Scene, Status, ToolResult


@dataclass(frozen=True)
class Config:
    # 145 段录制起始姿势的中位数，取整到 0.5 度；起始和结束姿势基本相同
    home: Joints = (-1.5, 25.0, 7.5, 64.0, -89.5)
    home_tolerance: float = 5.0  # 度
    home_speed: float = 30.0  # 度/秒
    # 回到 home 以后把夹爪合到这个目标，和录制的起始姿势一样；None 表示不动夹爪。
    # 合上不会让夹着的球掉下来，而且只在到家以后合，不会在垫子上碰到别的球
    home_gripper: float | None = None
    close_ticks: int = 15
    # 离 home 超过 near 时分三段走：先把肩关节抬到 raise_lift，再在高处走到 home 正上方，最后直着放低。
    # 不抬就转，手指会从侧面撞上盒边；太早放低，手指会贴着垫子滑回来，碰走还没收的球
    near: float = 10.0
    raise_lift: float = 15.0
    # home 加上这些角度，指尖就在 home 正上方约 7 cm；从那里匀速放低，指尖前后偏不到 0.5 cm
    above_home: Joints = (0.0, -22.0, 4.0, 8.0, 0.0)
    # 目标已经是 home，手臂却因为静摩擦停在 home_tolerance 以外超过 1 秒：目标再往前一点，最多这么多度。
    # 真机记录里，肩关节停住时离目标最远 7.7 度，离 8 度的界限很近
    home_push: float = 4.0
    max_lag: float = 15.0  # 度；回家时目标领先实际位置超过它，就当作被顶住
    period: float = 1 / 30  # 秒，与录制的 30 fps 相同
    pick_timeout: float = 60.0  # 秒；录制时每段最长 45 秒
    home_timeout: float = 15.0
    stop_timeout: float = 2.0


class _Halt(Exception):
    """执行中断，带着原因。"""

    def __init__(self, reason: Reason, detail: str):
        super().__init__(detail)
        self.reason, self.detail = reason, detail


def _distance(a: Joints, b: Joints) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


class _HomeMotion:
    """各关节匀速走向 home，到了再合上夹爪。离得远时先抬高，在高处走到 home 上方，再放低。

    从上一个目标往前走，不从读数往前走：静摩擦会让很小的一步推不动关节，
    如果每次都从读数重新算，目标就永远领先不了，手臂会一直停在原地。
    """

    def __init__(self, config: Config):
        self.config = config
        self.target: Joints | None = None
        self.legs: list[Joints] = []  # 还没走到的路点
        self.closing = config.close_ticks if config.home_gripper is not None else 0
        self.waited, self.push = 0, (0.0,) * 5

    def next(self, state: ArmState) -> Action | None:
        c = self.config
        if self.target is None:
            self.target = now = state.joints
            self.legs = [c.home]
            if _distance(now, c.home) > c.near:
                self.legs.insert(0, tuple(h + d for h, d in zip(c.home, c.above_home, strict=True)))
                if now[1] > c.raise_lift:
                    self.legs.insert(0, (now[0], c.raise_lift, *now[2:]))
        if _distance(state.joints, self.target) > c.max_lag:
            raise HardwareFault("回家时手臂跟不上目标，可能被顶住了")
        if not self.legs:
            return self._close()
        if self.target == self.legs[0] and _distance(state.joints, self.target) <= c.home_tolerance:
            self.legs.pop(0)
            if not self.legs:
                return self._close()
        if self.target == c.home:
            self.waited += 1
            if self.waited > 30:
                self.push = tuple(
                    max(-c.home_push, min(c.home_push, p + (0.1 if h > j else -0.1)))
                    if abs(h - j) > c.home_tolerance else p
                    for p, h, j in zip(self.push, c.home, state.joints, strict=True)
                )  # fmt: skip
        step = c.home_speed * c.period
        self.target = tuple(
            h if abs(h - t) <= step else t + (step if h > t else -step)
            for t, h in zip(self.target, self.legs[0], strict=True)
        )
        return Action(self._pushed())

    def _pushed(self) -> Joints:
        return tuple(t + p for t, p in zip(self.target, self.push, strict=True))

    def _close(self) -> Action | None:
        if self.closing == 0:
            return None
        self.closing -= 1
        return Action(self._pushed(), self.config.home_gripper)


class BallTools:
    def __init__(
        self, arm: Arm, camera: Camera, skill: Skill, config: Config = Config(), clock=time
    ):
        self.arm, self.camera, self.skill = arm, camera, skill
        self.config, self.clock = config, clock
        self._lock = threading.Lock()  # 同一时间只有一个工具使用硬件
        self._stopped = threading.Event()
        self._stop_note = ""

    # ---- 给规划器的四个工具 ----

    def observe(self) -> ToolResult:
        """看一眼三个球在哪里。手臂不动，停止之后也能用。"""
        return self._call("observe", self._observe)

    def pick_and_place(self, color: str) -> ToolResult:
        """把一个球放进盒子。只试一次，要不要重试由规划器决定。"""
        return self._call("pick_and_place", lambda: self._pick(color))

    def go_home(self) -> ToolResult:
        """回到起始姿势，再合上夹爪（如果设了 home_gripper）。"""
        return self._call("go_home", self._go_home)

    def stop(self) -> ToolResult:
        """停住并锁定。可以从另一个线程调用；之后要由人解锁才能再动。"""
        began = self.clock.monotonic()
        self._latch("调用了 stop()")  # 正在执行的动作会在下一拍之前看到它
        # 等动作循环退出后才碰手臂，避免两个线程同时用串口
        if not self._lock.acquire(timeout=self.config.stop_timeout):
            status, reason = Status.FAILED, Reason.TIMEOUT
            detail = "不能确认手臂已经停住：先扶住手臂，再断电"
        else:
            status, reason, detail = Status.OK, None, "已停住，扭矩保持"
            try:
                self.arm.hold()
            except Exception as e:
                status, reason = Status.FAILED, Reason.HARDWARE_ERROR
                detail = f"停止指令没有发出去：先扶住手臂，再断电（{e!r}）"
            finally:
                self._lock.release()
        return ToolResult("stop", status, reason, detail, None, self.clock.monotonic() - began)

    @property
    def stopped(self) -> bool:
        """已经锁定，要由人解锁。等大模型回答时也要看它，免得人按了停还在等。"""
        return self._stopped.is_set()

    # ---- 只给人用，不要交给规划器 ----

    def unlock(self) -> None:
        """人检查过手臂和桌面之后，解除停止锁定。"""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("还有工具在执行，不能解锁")
        try:
            self._stop_note = ""
            self._stopped.clear()
        finally:
            self._lock.release()

    # ---- 内部 ----

    def _latch(self, note: str) -> None:
        if not self._stopped.is_set():
            self._stop_note = note
        self._stopped.set()

    def _call(self, name: str, work) -> ToolResult:
        """占用硬件、计时，并补上工具名。"""
        began = self.clock.monotonic()
        if not self._lock.acquire(blocking=False):
            return ToolResult(name, Status.REJECTED, Reason.BUSY, "另一个工具还在执行")
        try:
            status, reason, detail, scene = work()
        finally:
            self._lock.release()
        return ToolResult(name, status, reason, detail, scene, self.clock.monotonic() - began)

    def _look(self) -> Scene:
        seen = self.camera.look()
        return {c: seen.get(c, Place.UNKNOWN) for c in Color}  # 没提到的球就是没看清

    def _observe(self):
        try:
            return Status.OK, None, "", self._look()
        except HardwareFault as e:
            return Status.FAILED, Reason.HARDWARE_ERROR, str(e), None

    def _go_home(self):
        if self._stopped.is_set():
            return self._refuse_stopped()
        try:
            self.arm.read()  # 先确认读得到手臂
        except HardwareFault as e:
            return Status.REJECTED, Reason.HARDWARE_ERROR, str(e), None
        try:
            self._run(lambda: _HomeMotion(self.config), self.config.home_timeout)
        except _Halt as h:
            return Status.FAILED, h.reason, h.detail, None
        return Status.OK, None, "", None

    def _pick(self, color: str):
        try:
            color = Color(color)
        except ValueError:
            allowed = "、".join(c.value for c in Color)
            return Status.REJECTED, Reason.INVALID_ARGUMENT, f"color 只能是 {allowed}", None
        if self._stopped.is_set():
            return self._refuse_stopped()

        # 前置条件：现在重新看，不相信规划器之前看到的画面
        try:
            state, before = self.arm.read(), self._look()
        except HardwareFault as e:
            return Status.REJECTED, Reason.HARDWARE_ERROR, str(e), None
        refuse = None
        if state.holding:
            refuse = Reason.GRIPPER_NOT_EMPTY, "夹爪里还有东西，请人取下"
        elif _distance(state.joints, self.config.home) > self.config.home_tolerance:
            refuse = Reason.NOT_AT_HOME, "技能是从起始姿势学的，先调用 go_home()"
        elif before[color] is Place.IN_BOX:
            refuse = Reason.ALREADY_IN_BOX, "这个球已经在盒子里"
        elif before[color] is Place.UNKNOWN:
            refuse = Reason.BALL_NOT_SEEN, "没看到这个球"
        if refuse:
            return Status.REJECTED, *refuse, before

        motion = None

        def start() -> Motion:
            nonlocal motion
            motion = self.skill.start(color)
            return motion

        try:
            gripped, holding = self._run(start, self.config.pick_timeout)
        except SkillRefused as e:
            return Status.REJECTED, e.reason, str(e), before
        except _Halt as h:
            return Status.FAILED, h.reason, h.detail, before
        try:
            after = self._look()
        except HardwareFault as e:  # 动作做完了，只是看不到结果
            return Status.UNCERTAIN, Reason.HARDWARE_ERROR, f"看不到结果：{e}", before
        failure = getattr(motion, "failure", None)
        return *self._judge(color, before, after, gripped, holding, failure), after

    @staticmethod
    def _judge(color: Color, before: Scene, after: Scene, gripped: bool, holding: bool, failure=None):
        """动作做完之后，根据画面和夹爪归类。技能自己说做完了不算数；说没做成，只用来说明原因。"""
        wrong = [
            c.value
            for c in Color
            if c is not color and before[c] is Place.ON_MAT and after[c] is Place.IN_BOX
        ]
        if wrong:
            return Status.FAILED, Reason.WRONG_BALL, f"放进盒子的是 {'、'.join(wrong)}"
        if holding:  # 球举在盒子上方时，画面里也可能像在盒子里
            return Status.UNCERTAIN, Reason.RESULT_UNCLEAR, "动作结束了，夹爪还夹着东西"
        if after[color] is Place.IN_BOX:
            return Status.OK, None, ""
        if after[color] is Place.UNKNOWN:
            return Status.UNCERTAIN, Reason.RESULT_UNCLEAR, "看不清球在哪里"
        if failure:
            return Status.FAILED, *failure
        if gripped:
            return Status.FAILED, Reason.DROPPED, "夹到过东西，但球还在垫子上"
        return Status.FAILED, Reason.NOT_GRASPED, "夹爪没有夹到东西"

    def _refuse_stopped(self):
        return Status.REJECTED, Reason.STOPPED, f"已锁定，要由人解锁：{self._stop_note}", None

    def _run(self, start, timeout: float) -> tuple[bool, bool]:
        """执行一个动作直到做完，返回（中途夹到过东西，结束时还夹着）。

        没有正常做完时，一定先让手臂停住，再抛 _Halt。
        硬件或技能出错还会锁定，因为原因不明时不该自动再动。
        """
        started = False
        try:
            motion = start()
            started = True
            return self._loop(motion, timeout)
        except SkillRefused as e:
            if not started:  # 还没有发送过目标：手臂没有动，不用停，也不用锁定
                raise
            self._latch(f"技能出错：{e!r}")
            halt = _Halt(Reason.SKILL_ERROR, repr(e))
        except _Halt as h:
            halt = h
        except SkillStopped as e:
            self._latch(f"合拢前检查停住了：{e}")
            halt = _Halt(Reason.CHECK_STOPPED, str(e))
        except HardwareFault as e:
            self._latch(f"硬件异常：{e}")
            halt = _Halt(Reason.HARDWARE_ERROR, str(e))
        except Exception as e:
            self._latch(f"技能出错：{e!r}")
            halt = _Halt(Reason.SKILL_ERROR, repr(e))
        except BaseException:  # 例如 Ctrl+C：先停住手臂，再照常退出
            self.arm.hold()
            raise
        try:
            self.arm.hold()
        except Exception as e:
            self._latch(f"手臂没有确认停住：{e!r}")
            halt = _Halt(
                Reason.HARDWARE_ERROR,
                f"{halt.detail}；停止指令也没有发出去，先扶住手臂，再断电（{e!r}）",
            )
        raise halt

    def _loop(self, motion: Motion, timeout: float) -> tuple[bool, bool]:
        clock, gripped = self.clock, False
        deadline = clock.monotonic() + timeout
        while True:
            tick = clock.monotonic()
            state = self.arm.read()
            gripped = gripped or state.holding
            action = motion.next(state)
            if action is None:
                return gripped, state.holding
            # 想好动作之后、发送之前再检查，算动作花的时间也计入超时
            if self._stopped.is_set():
                raise _Halt(Reason.STOPPED, self._stop_note)
            if clock.monotonic() >= deadline:
                raise _Halt(Reason.TIMEOUT, f"{timeout:g} 秒内没有做完")
            self.arm.send(action)
            clock.sleep(max(0.0, tick + self.config.period - clock.monotonic()))
