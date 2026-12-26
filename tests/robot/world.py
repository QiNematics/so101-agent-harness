"""模拟的手臂、球和两个相机，给合拢前检查的测试用。不导入 LeRobot，时间也是假的，所以一次抓取几秒就跑完。

- 手臂的关节有静摩擦，数字来自真机（训练线程的 check/tests/friction.py）：命令领先不够多，关节就不动。
- 腕部画面是画出来的：球在哪个像素，由检查自己用的手臂和相机模型算出，所以模型本身的误差测不出来。
- 前方画面是 2026-12-24 真机录像：粉球已经在盒子里，要收蓝球。
- 模型换成“照着录下的命令走”，命令来自 72 次对比测试里的一次蓝球。
"""

from pathlib import Path

import cv2
import numpy as np

from robot.grasp_check.arm import ball_place, fingertip, in_gripper, picture
from robot.grasp_check.guard import Trigger
from robot.so101 import JOINTS, KEYS

TAPE = np.load(Path(__file__).parent / "data/blue_grasp.npz")
PLANNED, JOINTS_SEEN = TAPE["planned"].astype(float), TAPE["joints"].astype(float)
_trigger = Trigger()
CLOSING = next(k for k, g in enumerate(PLANNED[:, 5]) if _trigger.update(g))
STILL = next(k for k in range(CLOSING + 8, len(PLANNED)) if np.ptp(JOINTS_SEEN[k - 7 : k + 1, 5]) < 0.4)
AT_CLOSING = JOINTS_SEEN[CLOSING]
USUAL_PX = np.array([473.0, 220.0])
USUAL = ball_place(AT_CLOSING, USUAL_PX)
VIDEOS = Path.home() / "three_balls/tries"
BLUE = (40, 90, 200)  # RGB
FINGER = np.array([(436, 286), (545, 305), (640, 332), (640, 480), (590, 480), (452, 332)])


def offset_seen_at(px):
    """球要放在哪里（往前，往盒子，cm），合拢前才会出现在腕部画面的 px。"""
    c, s = np.cos(np.radians(AT_CLOSING[0])), np.sin(np.radians(AT_CLOSING[0]))
    x, y = ball_place(AT_CLOSING, np.array(px, float)) - USUAL
    return x * c - y * s, x * s + y * c


class Rubbing:
    """五个有静摩擦的关节：命令减去位置超过 START 才动，动起来以后到 MOVE 才停。度。"""

    START = np.array([-1.0, -10.8, -4.7, -1.8, -0.5]), np.array([1.0, -1.0, -0.3, 0.9, 0.5])
    MOVE = np.array([-0.6, -8.5, -4.5, -1.0, -0.3]), np.array([0.6, -2.5, -1.0, 0.0, 0.3])
    FOLLOW = np.array([0.35, 0.5, 0.5, 0.35, 0.35])
    DELAY = (1, 2, 2, 1, 1)
    LOAD = 4.8  # 百分比/度

    def __init__(self, joints):
        self.joints, self.moving, self.sent = np.array(joints[:5], float), np.zeros(5), []

    def tick(self, command):
        self.sent = [*self.sent, np.array(command[:5], float)][-3:]
        late = [self.sent[max(len(self.sent) - 1 - d, 0)][j] for j, d in enumerate(self.DELAY)]
        ahead = np.array(late) - self.joints
        rub = np.array([1, np.interp(self.joints[1], [27, 45], [0.4, 1]), 1, 1, 1])
        self.moving = np.where(ahead < rub * self.START[0], -1, np.where(ahead > self.START[1], 1, self.moving))
        rest = np.where(
            self.moving < 0, np.minimum(ahead - rub * self.MOVE[0], 0),
            np.where(self.moving > 0, np.maximum(ahead - self.MOVE[1], 0), 0),
        )  # fmt: skip
        self.moving = np.where(np.abs(rest) < 0.05, 0, self.moving)
        self.joints = self.joints + self.FOLLOW * rest

    def load(self):
        return self.LOAD * np.abs(self.sent[-1] - self.joints) if self.sent else np.zeros(5)


def front_pictures():
    """（球还在垫子上时的 20 张，放好以后的 1 张），RGB。"""
    video, frames = cv2.VideoCapture(str(next(VIDEOS.glob("20261224_*_blue_040000")) / "video.mp4")), []
    while (got := video.read())[0]:
        frames.append(got[1][:, :640, ::-1].copy())
    return frames[:20], frames[-1]


class World:
    """robot、engine 和前方相机都由它充当。

    offsets：每次抓取时，球比“正好”的位置偏（往前，往盒子）多少 cm；最后一个一直用下去。
    slips：前几次合拢时球滑出去，夹空。
    finger：在腕部画面里画出下面那根手指，它会盖住球的一部分。形状照着 2026-12-26 第 7 轮的画面。
    hovers：模型从起始姿势开始时，一直停在那里；手臂先抬高了，才会去夹（第 2 次测试第 5 轮）。
    """

    def __init__(self, front, offsets=((0, 0),), slips=0, finger=False, hovers=False):
        self.hovers, self.hovering = hovers, False
        self.finger = finger
        self.before, self.after = front
        self.offsets, self.slips = list(offsets), slips
        self.arm = Rubbing(JOINTS_SEEN[0])
        self.gripper, self.held, self.opened, self.in_box = 1.5, False, False, False
        self.hidden, self.extra_load, self.stuck = False, 0.0, False
        self.n = self.at = 0
        self.closings, self.plans, self.sent, self.front_seen = [], [], [], []
        self.bus, self.target = self, None
        self.put(self.offsets.pop(0) if len(self.offsets) > 1 else self.offsets[0])

    def put(self, offset):
        c, s = np.cos(np.radians(AT_CLOSING[0])), np.sin(np.radians(AT_CLOSING[0]))
        ahead, box = offset
        self.ball = USUAL + np.array([ahead * c + box * s, -ahead * s + box * c])

    @property
    def joints(self):
        return np.r_[self.arm.joints, self.gripper]

    # ---- robot 和它的 bus ----

    def get_observation(self):
        self.n += 1
        return dict(zip(KEYS, self.joints.tolist(), strict=True)) | {"front": self.front(), "wrist": self.wrist()}

    def sync_read(self, name, motors=JOINTS, **_):
        if name == "Present_Position":
            return dict(zip(JOINTS, self.joints, strict=True))
        if name == "Present_Load":
            return dict(zip(motors, 10 * (self.arm.load() + self.extra_load), strict=True))
        return dict.fromkeys(motors, {"Present_Voltage": 52, "Present_Temperature": 30}[name])

    def send_action(self, action):
        goal = np.array([action[k] for k in KEYS])
        goal[:5] = self.arm.joints + np.clip(goal[:5] - self.arm.joints, -15, 15)
        self.sent.append(goal)
        if not self.stuck:
            self.arm.tick(goal)
        self.gripper += np.clip(goal[5] - self.gripper, -4, 4)
        if self.gripper > 10:
            if self.held:
                self.held, self.in_box = False, self.arm.joints[0] < -25  # 在盒子上方松开
            self.opened = True
        elif self.gripper < 6 and self.opened:
            self.opened = False
            off = in_gripper(self.joints, self.ball) - in_gripper(AT_CLOSING, USUAL)
            tip = fingertip(self.joints) - fingertip(AT_CLOSING)
            low = abs(tip[2]) < 2.5 and np.abs(tip[:2]).max() < 3  # 回家路上夹爪也会合，不算
            good = low and np.abs(off[:2]).max() < 0.9 and abs(off[2]) < 1.8
            self.held = bool(good and self.slips <= 0)
            if low:
                self.slips -= 1
                self.closings.append("held" if self.held else "empty")
                if not self.held and self.offsets:
                    self.put(self.offsets.pop(0) if len(self.offsets) > 1 else self.offsets[0])
        self.gripper = max(self.gripper, 4.6 if self.held else 1.5)
        return dict(zip(KEYS, goal, strict=True))

    # ---- 相机 ----

    def front(self):
        return (self.after if self.in_box else self.before[self.n % len(self.before)]).copy()

    def async_read(self, timeout_ms=0):
        self.n += 1
        return self.front()

    def wrist(self):
        noise = np.random.default_rng(self.n).integers(60, 90, (30, 40, 1), np.uint8)
        image = cv2.resize(noise, (640, 480))[..., None].repeat(3, 2)
        near = fingertip(self.joints)[2] < 12
        if (near or self.held) and not self.hidden and not self.in_box:
            px = (486, 278) if self.held else np.clip(picture(self.joints, self.ball), -500, 1500)
            cv2.circle(image, tuple(int(v) for v in px), 60, BLUE, -1)
        if self.finger and self.gripper > 15:
            cv2.fillPoly(image, [FINGER], (200, 195, 190))
        return image

    # ---- 模型 ----

    def reset(self):
        self.at = STILL if self.held else 0
        self.hovering = self.hovers and not self.held and self.arm.joints[1] > JOINTS_SEEN[0][1] - 15
        if self.hovers and not self.held and not self.hovering:  # 从录下的动作里，最接近现在姿势的地方接着走
            self.at = int(np.abs(PLANNED[:CLOSING, :5] - self.arm.joints).max(1).argmin())
        self.plans.append("held" if self.held else "start")

    def get_action(self, seen):
        self.front_seen.append(seen["front"])
        if self.hovering:
            return [*JOINTS_SEEN[0][:5].tolist(), 0.0]
        self.at = min(self.at + 1, len(PLANNED) - 1)
        return PLANNED[self.at].tolist()

    def coming(self):
        return np.zeros(20) if self.hovering else PLANNED[self.at + 1 : self.at + 21, 5]
