"""手臂接口和“做完了”的判断。robot 是假的，不导入 LeRobot。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agent.interfaces import Action, HardwareFault  # noqa: E402
from robot.marked_act import Finished  # noqa: E402
from robot.so101 import JOINTS, KEYS, Grip, So101Arm  # noqa: E402

HOME = (0.0, 21.0, 11.0, 61.0, -92.0)


class FakeRobot:
    """bus 也由它自己充当。每次最多走 15 度，和真机的限幅一样。"""

    def __init__(self):
        self.now, self.sent, self.camera_error, self.bus_error = [*HOME, 1.5], [], None, None
        self.bus = self

    def sync_read(self, _name, num_retry=0):
        if self.bus_error:
            raise ConnectionError(self.bus_error)
        return dict(zip(JOINTS, self.now, strict=True))

    def get_observation(self):
        if self.camera_error:
            raise TimeoutError(self.camera_error)
        return {f"{j}.pos": v for j, v in self.sync_read("").items()}

    def send_action(self, action):
        goal = [action[k] for k in KEYS]
        goal[:5] = [n + max(-15, min(15, g - n)) for g, n in zip(goal[:5], self.now)]
        self.sent.append(goal)
        return dict(zip(KEYS, goal, strict=True))


class Arm(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.arm = So101Arm(self.robot)

    def test_gripper_keeps_its_last_target(self):
        self.arm.send(Action(HOME, 0.0))
        self.robot.now[5] = 4.5  # 夹着球，合不拢
        self.arm.send(Action(HOME))
        self.assertEqual(self.robot.sent[-1][5], 0.0)

    def test_bad_targets_are_not_sent(self):
        for joints in ((float("nan"), *HOME[1:]), HOME[:4]):
            with self.assertRaises(HardwareFault):
                self.arm.send(Action(joints, 0.0))
        self.assertEqual(self.robot.sent, [])

    def test_hold_stops_a_lagging_arm_but_keeps_the_grip(self):
        self.arm.send(Action((14.0, *HOME[1:]), 0.0))
        self.robot.now[5] = 4.5
        self.arm.hold()
        self.assertEqual(self.robot.sent[-1], [*HOME, 0.0])

    def test_hold_works_without_cameras_and_reports_a_dead_bus(self):
        self.arm.send(Action((14.0, *HOME[1:]), 0.0))
        self.robot.camera_error = "相机掉线"
        self.arm.hold()
        self.assertEqual(len(self.robot.sent), 2)
        with self.assertRaises(HardwareFault):
            self.arm.read()
        self.robot.bus_error = "没有回应"
        with self.assertRaises(HardwareFault):
            self.arm.hold()

    def test_holding(self):
        grip = Grip()
        self.assertFalse(any(grip.update(1.5, 0.0) for _ in range(60)))  # 空夹爪
        self.assertFalse(any(grip.update(30 - k, 0.0) for k in range(10)))  # 正在合拢
        grip = Grip()
        self.assertTrue([grip.update(2.8, 0.0) for _ in range(20)][-1])  # 真机上最小的一次
        self.assertFalse(grip.update(2.8, 20.0))  # 命令张开，不算夹着


class FinishedRule(unittest.TestCase):
    def play(self, *parts, gripper=1.5):
        rule = Finished(HOME)
        for joints, ticks in parts:
            for _ in range(ticks):
                if rule.update(joints, gripper):
                    return True
        return False

    def test_rule(self):
        box, ball = (-45.0, 60.0, 0.0, 40.0, -92.0), (0.0, 70.0, 0.0, 40.0, -92.0)
        self.assertFalse(self.play((HOME, 300)), "还没有离开")
        self.assertFalse(self.play((HOME, 30), (box, 300)), "停在盒子上方")
        self.assertTrue(self.play((HOME, 30), (box, 30), (HOME, 40)))
        self.assertFalse(self.play((HOME, 30), (ball, 30), (HOME, 60)), "没去过盒子，要站稳更久")
        self.assertTrue(self.play((HOME, 30), (ball, 30), (HOME, 100)))
        self.assertFalse(self.play((HOME, 30), (box, 30), (HOME, 200), gripper=40.0), "夹爪张着")


if __name__ == "__main__":
    unittest.main()
