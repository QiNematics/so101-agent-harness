"""run_agent.py，但手臂是模拟的，画面和动作来自真机三次尝试的录像。不打开任何串口和相机。

真的 LeRobot 类照常运行，只换掉最底层：cv2.VideoCapture 和舵机总线。
模型换成“照着录像走”。PLAN 是每次抓球依次发生的事：
ok；miss（合拢了，但里面没有球）；short（球在指尖前面，检查要先挪过去）。
腕部画面是画出来的，因为检查挪手以后，录像里的腕部画面就对不上了。
EVENTS 收集手臂会收到的东西。
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from robot.grasp_check.arm import ball_place, fingertip, picture  # noqa: E402
from robot.grasp_check.guard import Trigger  # noqa: E402

TRIES = Path.home() / "three_balls/tries"
STEP = 3  # 每 3 帧取 1 帧，快一点跑完
PLAN = os.environ.get("PLAN", "ok ok ok").split()
FAULT = os.environ.get("FAULT", "")  # camera：第一次抓到一半，相机没有新画面
EVENTS = open(os.environ["EVENTS"], "a", buffering=1)


def event(text: str) -> None:
    EVENTS.write(f"{time.time():.3f} {text}\n")


def load(color: str):
    folder = next(TRIES.glob(f"20261224_*_{color}_040000"))
    video, frames = cv2.VideoCapture(str(folder / "video.mp4")), []
    while (got := video.read())[0]:
        if int(video.get(cv2.CAP_PROP_POS_FRAMES)) % STEP == 1:
            frames.append(cv2.imencode(".jpg", got[1], [cv2.IMWRITE_JPEG_QUALITY, 97])[1])
    return frames, np.load(folder / "joints.npz")["joints"][::STEP]


TAPES = {c: load(c) for c in ("pink", "blue", "green")}
ORDER = os.environ.get("ORDER", "pink blue green").split()
world = {"color": ORDER[0], "at": 0, "result": "ok", "dead": False, "held": False, "open": False, "joints": TAPES["pink"][1][0]}
RGB = {"pink": (230, 80, 140), "blue": (40, 90, 200), "green": (60, 170, 80)}


def command(joints):
    goal = joints.copy()
    goal[5] = goal[5] if goal[5] > 6 else 0.0
    return goal


def closing(color: str) -> int:
    trigger = Trigger()
    return next(k for k, j in enumerate(TAPES[color][1]) if trigger.update(command(j)[5]))


CLOSING = {c: closing(c) for c in TAPES}


def wrist_picture(n: int):
    image = np.full((480, 640, 3), 60 + n % 3, np.uint8)
    pose = TAPES[world["color"]][1][CLOSING[world["color"]]]
    px = np.array([420.0, 220.0]) if world["result"] == "short" else np.array([473.0, 220.0])
    if world["held"]:
        px = np.array([486.0, 278.0])
    elif fingertip(world["joints"])[2] < 12:
        px = np.clip(picture(world["joints"], ball_place(pose, px)), -500, 1500)
    else:
        return image
    return cv2.circle(image, tuple(int(v) for v in px), 60, RGB[world["color"]][::-1], -1)


class FakeCapture:
    def __init__(self, path, _backend=None) -> None:
        assert "video-index0" in str(path), path
        self.side = 640 if str(path) == os.environ["WRIST_CAM"] else 0
        self.values, self.open, self.n = {}, True, 0

    def isOpened(self) -> bool:  # noqa: N802
        return self.open

    def set(self, key, value) -> bool:
        self.values[key] = value
        return True

    def get(self, key) -> float:
        return self.values.get(key, 0)

    def release(self) -> None:
        self.open = False

    def read(self):
        time.sleep(1 / 30)
        while world["dead"] and self.open:
            time.sleep(0.05)
        self.n += 1
        if self.side:
            return True, wrist_picture(self.n)
        frames, at = TAPES[world["color"]][0], world["at"]
        if world["result"] == "miss":
            at = 0  # 没夹到，球一直在原来的地方
        at = max(at, 3) - self.n % 4  # 真的画面每张都有一点不同，完全不变会被当作相机卡住
        both = cv2.imdecode(frames[min(at, len(frames) - 1)], cv2.IMREAD_COLOR)
        return True, both[:, self.side : self.side + 640].copy()


class Tape:
    """代替 ActEngine：依次给出录像里的关节。"""

    def __init__(self, _checkpoint, _robot, _device):
        self.colors = iter(ORDER)
        self.left = list(PLAN)

    def warm_up(self) -> None:
        pass

    def reset(self) -> None:
        if world["held"]:  # 检查自己合拢以后，让模型从“夹着球”重新开始
            world["at"] = CLOSING[world["color"]] + 15
            return
        if world["at"] == 0 or world["result"] != "miss":
            world["color"] = next(self.colors)
        world.update(at=0, result=self.left.pop(0) if self.left else "ok")
        event(f"PICK {world['color']} {world['result']}")

    def get_action(self, seen):
        assert seen["front"].std(axis=2).max() > 50, "没有画圈"
        joints = TAPES[world["color"]][1]
        world["at"] = min(world["at"] + 1, len(joints) - 1)
        if FAULT == "camera" and world["at"] == len(joints) // 2:
            world["dead"] = True
        return command(joints[world["at"]]).tolist()

    def coming(self):
        return np.array([command(j)[5] for j in TAPES[world["color"]][1][world["at"] + 1 :][:20]])


import lerobot.robots.so_follower.so_follower as so  # noqa: E402

RealBus = so.SerialMotorsBus


class FakePort:
    def set_torque(self, ids, enabled, retries=0) -> dict:
        event(f"TORQUE {'on' if enabled else 'off'}")
        return {}

    def close(self) -> None:
        event("PORT closed")


class FakeBus(RealBus):
    """LeRobot 的总线，但串口不存在。"""

    def _open_bus(self):
        event("PORT open")
        start = TAPES["pink"][1][0].tolist() if not os.environ.get("BAD_REST") else [-60, 60, 0, 60, -90, 2]
        self.position = dict(zip(self.motors, start, strict=True))
        return FakePort()

    def _handshake(self) -> None:
        pass

    @property
    def is_calibrated(self) -> bool:
        return True

    def configure_motors(self, *_, **__) -> None:
        pass

    def set_operating_mode(self, *_, **__) -> None:
        pass

    def write(self, *_, **__) -> None:
        pass

    def write_calibration(self, *_, **__) -> None:
        event("CALIBRATION WRITTEN")

    def sync_read(self, name, *_, **__):
        if name != "Present_Position":
            value = {"Present_Load": 0, "Present_Voltage": 52, "Present_Temperature": 30}[name]
            return dict.fromkeys(list(self.position)[:5], value)
        return dict(self.position)

    def sync_write(self, name, values, **_) -> None:
        assert name == "Goal_Position", name
        self.position.update(values)
        event("GOAL " + " ".join(f"{v:.2f}" for v in self.position.values()))
        world["joints"] = np.array(list(self.position.values()))
        if values["gripper"] > 10:
            world.update(open=True, held=False)
        elif values["gripper"] < 6 and world["open"]:
            tip = fingertip(world["joints"]) - fingertip(TAPES[world["color"]][1][CLOSING[world["color"]]])
            low = np.abs(tip).max() < 3  # 在球上方或回家路上合拢，都夹不到球
            world.update(open=False, held=low and world["result"] != "miss")
        self.position["gripper"] = max(values["gripper"], 4.6 if world["held"] else 1.5)


def forbidden(*_, **__):
    raise AssertionError("打开了真的串口")


so.SerialMotorsBus = FakeBus
RealBus._open_bus = forbidden
cv2.VideoCapture = FakeCapture

import run_agent  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_agent.main(make_engine=Tape))
