"""用画出来的假画面检查判断规则。真实画面上的准确率见 scripts/evaluation/eval_ball_vision.py。"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agent.interfaces import HardwareFault  # noqa: E402
from agent.results import Color, Place, Reason, Status  # noqa: E402
from agent.tools import BallTools  # noqa: E402
from perception.balls import FrontCamera, analyse, box_moved  # noqa: E402
from tests.agent.fakes import FakeArm, FakeSkill  # noqa: E402

BGR = {Color.PINK: (190, 145, 230), Color.BLUE: (217, 160, 30), Color.GREEN: (120, 190, 95)}
MAT, IN, OVER_WALL = (150, 300), (500, 220), (500, 330)


def picture(blobs, arm=False):
    """黑色桌面、带黄边的盒子，再加上给定的球：[(颜色, 圆心, 半径)]。"""
    image = np.full((480, 640, 3), 25, np.uint8)
    cv2.rectangle(image, (400, 120), (600, 280), (170, 185, 190), -1)
    cv2.rectangle(image, (400, 120), (600, 280), (60, 200, 230), 7)
    for color, center, radius in blobs:
        cv2.circle(image, center, radius, BGR[color], -1)
    if arm:  # 白色手臂从上方伸进盒子，挡住一段黄边
        cv2.rectangle(image, (480, 0), (530, 200), (240, 240, 240), -1)
    return image


class Analyse(unittest.TestCase):
    def test_each_color_in_each_place(self):
        for color in Color:
            for center, place in [(MAT, Place.ON_MAT), (IN, Place.IN_BOX), (OVER_WALL, Place.ON_MAT)]:
                with self.subTest(color=color.value, center=center):
                    scene = analyse(picture([(color, center, 25)])).scene
                    self.assertEqual(scene.pop(color), place)
                    self.assertEqual(set(scene.values()), {Place.UNKNOWN})

    def test_covered_rim_is_never_a_success(self):
        scene = analyse(picture([(Color.PINK, IN, 25)], arm=True)).scene
        self.assertEqual(scene[Color.PINK], Place.UNKNOWN)

    def test_two_blobs_of_one_color(self):
        scene = analyse(picture([(Color.BLUE, IN, 25), (Color.BLUE, MAT, 20)])).scene
        self.assertEqual(scene[Color.BLUE], Place.UNKNOWN)

    def test_reflection_on_the_box_wall(self):
        image = picture([(Color.PINK, (350, 300), 25)])
        cv2.rectangle(image, (385, 260), (395, 340), BGR[Color.PINK], -1)
        self.assertEqual(analyse(image).scene[Color.PINK], Place.ON_MAT)

    def test_black_picture(self):
        scene = analyse(np.zeros((480, 640, 3), np.uint8)).scene
        self.assertEqual(set(scene.values()), {Place.UNKNOWN})


class BoxMoved(unittest.TestCase):
    def test_compares_with_the_recordings(self):
        def box(x, y, angle):
            return cv2.boxPoints(((x, y), (180, 200), angle))

        self.assertEqual(box_moved(box(500, 233, 85)), "")
        self.assertEqual(box_moved(box(500, 233, 89.5)), "")
        self.assertIn("斜了约 9 度", box_moved(box(517, 202, 76)))
        self.assertIn("斜了约 9 度", box_moved(box(500, 233, 4)))
        self.assertIn("中心在", box_moved(box(400, 233, 85)))
        self.assertTrue(box_moved(None))


class Look(unittest.TestCase):
    def test_frames_must_agree(self):
        moving = iter([picture([(Color.PINK, c, 25)]) for c in (MAT, MAT, IN)])
        self.assertEqual(FrontCamera(lambda: next(moving)).look()[Color.PINK], Place.UNKNOWN)
        still = FrontCamera(lambda: picture([(Color.PINK, IN, 25)]))
        self.assertEqual(still.look()[Color.PINK], Place.IN_BOX)

    def test_observe_uses_it(self):
        def lost():
            raise HardwareFault("相机掉线")

        for grab, status, reason in [
            (lambda: picture([(Color.GREEN, MAT, 25)]), Status.OK, None),
            (lost, Status.FAILED, Reason.HARDWARE_ERROR),
        ]:
            result = BallTools(FakeArm(), FrontCamera(grab), FakeSkill()).observe()
            self.assertEqual((result.status, result.reason), (status, reason))


if __name__ == "__main__":
    unittest.main()
