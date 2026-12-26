"""给模型看的画面里，盒子里原有的球要抹掉，别的都不能动。画面是画出来的。"""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agent.interfaces import ArmState  # noqa: E402
from agent.results import Color  # noqa: E402
from robot.empty_box import EmptyBox  # noqa: E402
from robot.marked_act import Finished, _Motion  # noqa: E402

PINK, BLUE, GREEN = (235, 120, 150), (30, 150, 225), (90, 200, 110)  # RGB
INSIDE, OTHER = (480, 260), (540, 200)


def scene(*balls, rim=True):
    """balls 是（颜色，位置）。"""
    image = np.full((480, 640, 3), 25, np.uint8)
    cv2.rectangle(image, (400, 130), (600, 310), (185, 180, 165), -1)
    if rim:
        cv2.rectangle(image, (400, 130), (600, 310), (240, 200, 60), 8)
    for color, place in balls:
        cv2.circle(image, place, 24, color, -1)
    return image


def seen(image, color, place):
    """这个位置还有没有球。"""
    return np.abs(image[place[1], place[0]].astype(int) - color).max() < 20


class Empty(unittest.TestCase):
    def test_old_balls_go_and_the_rest_stays(self):
        first = scene((PINK, INSIDE), (BLUE, OTHER), (GREEN, (150, 200)))
        out = EmptyBox([first])(first)
        self.assertLess(np.abs(out[130:310, 410:590].astype(int) - scene()[130:310, 410:590]).max(), 40)
        np.testing.assert_array_equal(out[:, :390], first[:, :390])  # 垫子上的球不动

    def test_a_new_ball_and_the_arm_stay_visible(self):
        empty = EmptyBox([scene((PINK, INSIDE))])
        self.assertTrue(seen(empty(scene((PINK, INSIDE), (GREEN, OTHER))), GREEN, OTHER))
        arm = scene((PINK, INSIDE))
        cv2.rectangle(arm, (460, 0), (500, 280), (250, 250, 250), -1)  # 手指伸到原来那个球上方
        np.testing.assert_array_equal(empty(arm)[INSIDE[1], INSIDE[0]], (250, 250, 250))

    def test_empty_box_changes_nothing(self):
        first = scene((PINK, (150, 200)))
        self.assertIs(EmptyBox([first])(first), first)

    def test_uses_a_frame_that_shows_the_whole_rim(self):
        good, bad = scene((PINK, INSIDE)), scene((PINK, INSIDE), rim=False)
        self.assertEqual(len(EmptyBox([good, bad]).balls), 1)
        with self.assertRaises(ValueError):
            EmptyBox([bad])


class GiveUp(unittest.TestCase):
    def ticks(self, joints, holding, gripper=20.0):
        """模型一直停在一个地方，技能过多久结束。"""
        home, goal = (0.0, 21.0, 11.0, 61.0, -92.0), [0.0] * 6
        keys = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
        latest = {f"{k}.pos": v for k, v in zip(keys, (*joints, gripper))} | {"front": scene(), "wrist": scene()}
        arm = types.SimpleNamespace(latest=latest)
        engine = types.SimpleNamespace(get_action=lambda _: goal)
        same = types.SimpleNamespace(mark_front=lambda f, _: f, mark_wrist=lambda w: w)
        motion = _Motion(arm, engine, (150, 200), Finished(home), EmptyBox([scene()]), Color.BLUE)
        with mock.patch.dict(sys.modules, marker=same):
            for n in range(1500):
                if motion.next(ArmState(joints, holding)) is None:
                    return n
        return None

    def test_only_without_a_ball_and_before_the_box(self):
        table, box = (-5.0, 60.0, -20.0, 60.0, -92.0), (-35.0, 50.0, -50.0, 60.0, -92.0)
        self.assertEqual(self.ticks(table, False), 1200)
        self.assertEqual(self.ticks(table, False, gripper=1.5), 300)  # 没抬高过，夹爪也没张开过
        self.assertIsNone(self.ticks(table, True))
        self.assertIsNone(self.ticks(box, False))


if __name__ == "__main__":
    unittest.main()
