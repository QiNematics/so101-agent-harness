"""抓球技能：标球的 ACT。看球、画圈和模型都用 ~/three_balls 里已经在真机上验证过的那一套。

~/three_balls/mark 只导入、不修改：训练和真机用的是同一段画圈代码，抄一份就可能慢慢变得不一样。
"""

import sys
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from agent.interfaces import Action, ArmState, Joints, SkillRefused, SkillStopped
from agent.results import Color, Place, Reason
from perception.balls import analyse

from .checked_grasp import GraspCheck
from .empty_box import EmptyBox
from .grasp_check.arm import fingertip
from .grasp_check.guard import Tick
from .grasp_check.wrist import find
from .my_done import is_done
from .so101 import KEYS, So101Arm, fresh_frames

TASK = "Put the marked ball into the box"
# look.examine 只给中文说明，这里按里面的话分类；认不出的都算 NOT_PICKABLE。测试会核对这些话没有变
REFUSALS = {"没有录过的位置": Reason.OUT_OF_RANGE, "太近了": Reason.TOO_CLOSE}


def use_mark_code(folder: Path) -> None:
    """让 look、marker、tries 可以导入。"""
    if not (folder / "marker.py").exists():
        raise FileNotFoundError(f"没有标球程序：{folder}")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

OPEN = 10.0  # 夹爪读数大于它就是张开的；合拢前的录制都在 15 以上


class Finished:
    """模型不会说“做完了”，所以看手臂：离开过起始姿势，又回到附近，而且站稳了。

    去过盒子那边，站稳 1 秒就算；没去过，可能只是在犹豫，要站稳 3 秒。
    """

    AWAY, NEAR, NEAR_PAN = 40.0, 30.0, 12.0  # 度
    BOX_PAN = -25.0  # 底座转过这里，就是到了盒子那边
    STILL = 1.5  # 度
    CLOSED = 12.0  # 夹爪读数；还张着就不算做完
    TICKS, SLOW_TICKS = 30, 90

    def __init__(self, home: Joints):
        self.home = np.array(home)
        self.recent: deque = deque(maxlen=self.SLOW_TICKS + 1)
        self.away = self.box = False

    def update(self, joints: Joints, gripper: float) -> bool:
        now = np.array(joints)
        self.recent.append(now)
        off = np.abs(now - self.home)
        self.away |= bool(off.max() > self.AWAY)
        self.box |= bool(now[0] < self.BOX_PAN)
        ticks = self.TICKS if self.box else self.SLOW_TICKS
        if not self.away or len(self.recent) <= ticks or gripper > self.CLOSED:
            return False
        if off[0] > self.NEAR_PAN or off.max() > self.NEAR:
            return False
        return bool(np.ptp(np.array(self.recent)[-ticks - 1 :], axis=0).max() < self.STILL)


class MarkedAct:
    """agent.interfaces.Skill 的实现。

    engine 有 reset()、get_action(画面和关节)，后者返回 6 个目标；还有 coming()，计划里后面的夹爪目标。
    make_check(home, engine.reset) 给每次抓取造一个合拢前检查；None 表示不检查，和以前一样。
    """

    def __init__(
        self,
        arm: So101Arm,
        front_camera,
        engine,
        home: Joints,
        on_look: Callable[[Color, np.ndarray, np.ndarray], None] = lambda color, picture, model: None,
        make_check: Callable[..., GraspCheck] | None = None,
    ):
        self.arm, self.camera, self.engine, self.home = arm, front_camera, engine, home
        self.on_look, self.make_check = on_look, make_check
        self.stuck: set[Color] = set()  # 上一次模型没有动起来的球，下一次先抬高手臂再开始

    def start(self, color: Color):
        from look import FRAMES, examine, picture
        from marker import mark_front

        frames = fresh_frames(self.camera, FRAMES)
        look = examine(frames, color.value)
        if look.problem:
            reason = next((r for words, r in REFUSALS.items() if words in look.problem), Reason.NOT_PICKABLE)
            raise SkillRefused(look.problem, reason)
        # look.question 只是说别的球不在垫子上。真机验证过，盒子里有球也能继续，所以不问
        empty = EmptyBox(frames)
        self.on_look(color, picture(frames[-1], look.target), mark_front(empty(frames[-1]), look.target))
        self.engine.reset()
        # 每次抓取都从这里开始，重试也一样：重新看球、重新画圈、重新记下盒子里有哪些球要抹掉
        check = self.make_check(self.home, self.engine.reset) if self.make_check else None
        lift = color in self.stuck
        self.stuck.discard(color)
        return _Motion(self.arm, self.engine, look.target, Finished(self.home), empty, color, check, lift, self.stuck.add)


class _Motion:
    # 模型动了 40 秒还没到盒子那边，手里也没有球，就当作没夹到，早点结束好重试。
    # 145 段录制最慢 29 秒到盒子；真机上有一次第一下没夹到，模型自己第二下夹到了，32 秒到盒子，所以不能更短
    # 检查自己挪手的时间不算在内
    GIVE_UP_TICKS = 1200
    # 模型停在起始姿势附近不动：第 2 次测试第 5 轮，同样停了 4 次。以前每一次尝试和 145 段录制，指尖都在 7.4 秒内
    # 抬高了 3 cm，所以 10 秒还没有、夹爪也没张开过，就结束这一次。下一次先把手臂抬高：从高处看，模型会往球那边去
    STUCK_TICKS, RISEN_CM = 300, 3.0
    LIFT_DEG, LIFT_TICKS, LIFT_WAIT = 25.0, 45, 10  # 只动第二个关节，指尖升高约 10 cm，录制里去夹球也经过这里
    DONE_EVERY, DONE_FRAMES = 5, 30  # 每 5 拍记一帧给 is_done，留最近 30 帧
    AWAY_PAN = -15.0  # 底座转回到这里，手臂就不在盒子上方了；放球时在 -30 以外

    def __init__(
        self,
        arm: So101Arm,
        engine,
        target: tuple[float, float],
        finished: Finished,
        empty: EmptyBox,
        color: Color,
        check: GraspCheck | None = None,
        lift: bool = False,
        on_stuck: Callable[[Color], None] = lambda color: None,
    ):
        self.arm, self.engine, self.target, self.finished = arm, engine, target, finished
        self.empty, self.color, self.check = empty, color, check
        self.ticks = 0  # 模型动了多久
        self.failure = None
        self._wrist = None
        self.lift, self.on_stuck = lift, on_stuck
        self.lifted, self.start, self.risen = 0, None, lift
        self.placing = 0  # 到过盒子那边以后，过了几拍
        self.frames: deque = deque(maxlen=self.DONE_FRAMES)

    def next(self, state: ArmState) -> Action | None:
        from marker import mark_front, mark_wrist

        seen = self.arm.latest  # 工具刚刚读过，不再读一次
        now = np.array([seen[k] for k in KEYS])
        if self.start is None:
            self.start = now
        if self.lift:
            return self._lift()
        done = self.finished.update(state.joints, seen["gripper.pos"]) or self._put_down(now, seen["front"])
        if self.check is None or self.check.policy_moves:
            self.ticks += 1
            self.risen = self.risen or now[5] > OPEN or fingertip(now)[2] > fingertip(self.start)[2] + self.RISEN_CM
            if not self.risen and self.ticks > self.STUCK_TICKS:
                self.failure = Reason.STUCK, f"模型 {self.STUCK_TICKS // 30} 秒没有动起来"
                self.on_stuck(self.color)
                return None
            # 球靠近盒子时，去夹它底座也会转过 BOX_PAN；有检查时，确认夹住过才算去放球
            placing = self.finished.box and (self.check is None or self.check.done)
            if done or self.ticks > self.GIVE_UP_TICKS and not placing and not state.holding:
                return None
        marked = {k: seen[k] for k in KEYS}
        marked["front"] = mark_front(self.empty(seen["front"]), self.target)
        marked["wrist"] = mark_wrist(seen["wrist"])
        goal = [float(v) for v in self.engine.get_action(marked)]
        if self.check:
            goal = self._checked(goal, seen)
            if self.check.failure:
                self.failure = self.check.failure
                return None
        return Action(tuple(goal[:5]), goal[5])

    def _lift(self) -> Action:
        """平稳地抬高，停一下，然后让模型从这里重新开始。"""
        if self.lifted == 0 and self.check is not None:
            if self.check.allow and not self.check.allow("先把手臂抬高约 10 cm，再让模型开始"):  # --step：等人按 Enter
                return Action(tuple(self.start[:5].tolist()), float(self.start[5]))
            self.check.say("上一次模型没有动起来，这次先抬高手臂再开始。")
            self.check.note("LIFT FIRST")
        self.lifted += 1
        part = min(self.lifted / self.LIFT_TICKS, 1.0)
        goal = self.start.copy()
        goal[1] -= self.LIFT_DEG * part * part * (3 - 2 * part)
        if self.lifted >= self.LIFT_TICKS + self.LIFT_WAIT:
            self.lift = False
            self.engine.reset()
        return Action(tuple(goal[:5].tolist()), float(goal[5]))

    def _put_down(self, now: np.ndarray, front: np.ndarray) -> bool:
        """到过盒子那边以后，给 Qi 的 is_done 准备每一帧。"""
        if not self.finished.box or self.check is not None and not self.check.done:
            return False
        self.placing += 1
        if self.placing % self.DONE_EVERY:
            return False
        scene = analyse(front[..., ::-1]).scene
        self.frames.append({"ball_in_box": scene[self.color] is Place.IN_BOX, "arm_away": bool(now[0] > self.AWAY_PAN)})
        done = is_done(list(self.frames)) is True
        if done and self.check is not None:
            self.check.note("is_done", frames=len(self.frames))
        return done

    def _checked(self, goal: list[float], seen: dict) -> list[float]:
        """模型想做的动作进去，真正要发的动作出来。检查看原来的彩色腕部画面，不是给模型的灰色画面。"""
        wrist = seen["wrist"]
        fresh, self._wrist = wrist is not self._wrist, wrist

        def spot():
            # 夹爪张开时，也认被手指盖住一部分的球；合上以后判断有没有夹住，还用原来的认法
            ball = find(wrist, self.color.value, covered=seen["gripper.pos"] > OPEN)
            return None if ball is None else (ball.x, ball.y)

        now = Tick(
            [seen[k] for k in KEYS], spot, fresh, 0.0,
            coming=self.engine.coming, load=self.arm.load, health=self.arm.health,
        )  # fmt: skip
        sent = self.check.step(np.array(goal), now)
        if self.check.stopped:
            raise SkillStopped(self.check.stopped)
        return [float(v) for v in sent]


class ActEngine:
    """直接用 LeRobot 自己的 SyncInferenceEngine，所以和 run_marked.sh 走的是同一段推理代码。"""

    def __init__(self, checkpoint: Path, robot, device: str = "cuda"):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot.inference import SyncInferenceEngine
        from lerobot.utils.constants import OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.pretrained_path, config.device = str(checkpoint), device
        policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config)
        policy = policy.to(device).eval()
        before, after = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        features = hw_to_dataset_features(robot.observation_features, OBS_STR)
        self._frame = lambda seen: build_dataset_frame(features, seen, prefix=OBS_STR)
        self._engine = SyncInferenceEngine(
            policy, before, after, features, list(KEYS), TASK, device, robot.name
        )

    def reset(self) -> None:
        self._engine.reset()

    def get_action(self, seen: dict) -> list[float]:
        return self._engine.get_action(self._frame(seen)).tolist()

    def coming(self) -> np.ndarray:
        """模型计划里还没执行的夹爪目标，最多 20 个。检查用它分清“真的要合”和“抖了一下”。"""
        import torch

        queue = list(self._engine._policy._action_queue)[:20]
        if not queue:
            return np.zeros(0)
        return self._engine._postprocessor(torch.cat(queue)).float().cpu().numpy()[:, 5]

    def warm_up(self) -> None:
        """第一次推理很慢，在手臂上力之前先跑一次。"""
        blank = np.zeros((480, 640, 3), np.uint8)
        self.get_action({**dict.fromkeys(KEYS, 0.0), "front": blank, "wrist": blank})
        self.reset()
