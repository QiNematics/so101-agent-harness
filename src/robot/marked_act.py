"""抓球技能：标球的 ACT。看球、画圈和模型都用 ~/three_balls 里已经在真机上验证过的那一套。

~/three_balls/mark 只导入、不修改：训练和真机用的是同一段画圈代码，抄一份就可能慢慢变得不一样。
"""

import sys
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from agent.interfaces import Action, ArmState, Joints, SkillRefused
from agent.results import Color

from .empty_box import EmptyBox
from .so101 import KEYS, So101Arm, fresh_frames

TASK = "Put the marked ball into the box"


def use_mark_code(folder: Path) -> None:
    """让 look、marker、tries 可以导入。"""
    if not (folder / "marker.py").exists():
        raise FileNotFoundError(f"没有标球程序：{folder}")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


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

    engine 有 reset() 和 get_action(画面和关节)，后者返回 6 个目标。
    """

    def __init__(
        self,
        arm: So101Arm,
        front_camera,
        engine,
        home: Joints,
        on_look: Callable[[Color, np.ndarray, np.ndarray], None] = lambda color, picture, model: None,
    ):
        self.arm, self.camera, self.engine, self.home = arm, front_camera, engine, home
        self.on_look = on_look

    def start(self, color: Color):
        from look import FRAMES, examine, picture
        from marker import mark_front

        frames = fresh_frames(self.camera, FRAMES)
        look = examine(frames, color.value)
        if look.problem:
            raise SkillRefused(look.problem)
        # look.question 只是说别的球不在垫子上。真机验证过，盒子里有球也能继续，所以不问
        empty = EmptyBox(frames)
        self.on_look(color, picture(frames[-1], look.target), mark_front(empty(frames[-1]), look.target))
        self.engine.reset()
        return _Motion(self.arm, self.engine, look.target, Finished(self.home), empty)


class _Motion:
    # 40 秒还没到盒子那边，手里也没有球，就当作没夹到，早点结束好重试。
    # 145 段录制最慢 29 秒到盒子；真机上有一次第一下没夹到，模型自己第二下夹到了，32 秒到盒子，所以不能更短
    GIVE_UP_TICKS = 1200

    def __init__(
        self, arm: So101Arm, engine, target: tuple[float, float], finished: Finished, empty: EmptyBox
    ):
        self.arm, self.engine, self.target, self.finished = arm, engine, target, finished
        self.empty, self.ticks = empty, 0

    def next(self, state: ArmState) -> Action | None:
        from marker import mark_front, mark_wrist

        seen = self.arm.latest  # 工具刚刚读过，不再读一次
        if self.finished.update(state.joints, seen["gripper.pos"]):
            return None
        self.ticks += 1
        if self.ticks > self.GIVE_UP_TICKS and not self.finished.box and not state.holding:
            return None
        marked = {k: seen[k] for k in KEYS}
        marked["front"] = mark_front(self.empty(seen["front"]), self.target)
        marked["wrist"] = mark_wrist(seen["wrist"])
        goal = [float(v) for v in self.engine.get_action(marked)]
        return Action(tuple(goal[:5]), goal[5])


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

    def warm_up(self) -> None:
        """第一次推理很慢，在手臂上力之前先跑一次。"""
        blank = np.zeros((480, 640, 3), np.uint8)
        self.get_action({**dict.fromkeys(KEYS, 0.0), "front": blank, "wrist": blank})
        self.reset()
