"""标定流程测试，用假的舵机，不连接手臂。"""

import json, threading, time, numpy as np, pytest

pytest.importorskip("lerobot")
import calibrate_follower as c
from lerobot.motors import MotorCalibration

OLD = json.loads((c.BACKUP / "follower_old.json").read_text())
NAMES = list(OLD)


class Bus:
    """raw = 编码器绝对读数；present = raw - homing (mod 4096)，与 Feetech 相同。"""

    def __init__(s, mid_err=0, glitch=False):
        s.motors = dict.fromkeys(NAMES)
        s.cal = {n: MotorCalibration(**OLD[n]) for n in NAMES}
        s.glitch, s.k = glitch, 0
        s.phys = {
            n: (
                (OLD[n]["range_min"] + OLD[n]["homing_offset"] - 20),
                (OLD[n]["range_max"] + OLD[n]["homing_offset"] + 60),
            )
            for n in NAMES
        }
        s.raw = {n: sum(s.phys[n]) / 2 + mid_err for n in NAMES}
        s.raw["wrist_roll"] = 2048 + OLD["wrist_roll"]["homing_offset"]

    def disable_torque(s, num_retry=0):
        pass

    def sync_read(s, _, names, normalize, num_retry):
        s.k += 1
        r = {n: int(s.raw[n] - s.cal[n].homing_offset) % 4096 for n in names}
        if s.glitch and s.k % 37 == 0:
            r = {n: 5 for n in r}
        return r

    def set_half_turn_homings(s):
        h = {n: int(s.raw[n] % 4096) - 2047 for n in NAMES}
        for n in NAMES:
            s.cal[n] = MotorCalibration(OLD[n]["id"], 0, h[n], 0, 4095)
        return h

    def write_calibration(s, new):
        s.cal = dict(new)

    def read_calibration(s):
        return dict(s.cal)


def user(bus, short=()):
    st = dict(j=None, run=0, seen={})

    def ask(text):
        if "第" in text and "遍" in text:
            return ""
        if text == "":  # 正在记录：把当前关节推到两端
            j = st["j"] = list(c.JOINTS)[st["run"]]
            k = st["seen"][j] = st["seen"].get(j, 0) + 1
            lo, hi = bus.phys[j]
            mid = bus.raw[j]
            if j in short and k == 1:
                hi -= 200
            for x in (lo, hi):
                bus.raw[j] = x
                time.sleep(0.12)
            bus.raw[j] = mid
            if k >= (3 if j in short else 2):
                st["run"] += 1
        return ""

    return ask


def run(bus, **k):
    return c.calibrate(bus, OLD, MotorCalibration, user(bus, **k), lambda s: None)


def mid_raw(d):
    return (d.range_min + d.range_max) / 2 + d.homing_offset


@pytest.mark.parametrize("kw", [dict(), dict(glitch=True), dict(mid_err=100)])
def test_zero_is_middle_of_stops(kw):
    b = Bus(**kw)
    new = run(b)
    for j in c.JOINTS:
        assert abs((mid_raw(new[j]) - sum(b.phys[j]) / 2 + 2048) % 4096 - 2048) <= 1.5
    assert (new["wrist_roll"].range_min, new["wrist_roll"].range_max) == (0, 4095)
    assert abs(c.compare(OLD, new)["elbow_flex"] - 20 * c.DEG) < 0.2


def test_incomplete_range_is_repeated():
    b = Bus()
    new = run(b, short=("elbow_flex",))
    assert abs(mid_raw(new["elbow_flex"]) - sum(b.phys["elbow_flex"]) / 2) <= 1.5


def test_bad_middle_pose_is_refused():
    b = Bus(mid_err=600)
    n = [0]

    def ask(t):
        n[0] += 1
        if n[0] > 2:
            raise KeyboardInterrupt
        return ""

    with pytest.raises(KeyboardInterrupt):
        c.calibrate(b, OLD, MotorCalibration, ask, lambda s: None)
    assert b.cal["elbow_flex"].homing_offset == OLD["elbow_flex"]["homing_offset"]  # 还没写任何东西
