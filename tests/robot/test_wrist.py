"""在腕部画面里找球：完整的、被手指盖住的、不是球的。"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from robot.grasp_check.wrist import find  # noqa: E402

DATA = Path(__file__).parent / "data"
COLORS = {"pink": (230, 80, 140), "blue": (40, 90, 200), "green": (60, 170, 80)}
GREY = (200, 195, 190)


def picture():
    return np.random.default_rng(0).integers(20, 45, (480, 640, 1), np.uint8).repeat(3, 2)


class Covered(unittest.TestCase):
    def test_round_seven(self):
        """真机画面：手指压在绿球上。"""
        image = cv2.imread(str(DATA / "covered_green.jpg"))[..., ::-1].copy()
        self.assertIsNone(find(image, "green"))
        ball = find(image, "green", covered=True)
        self.assertLess(np.hypot(ball.x - 448, ball.y - 306), 6)
        self.assertIsNone(find(image, "blue", covered=True))
        self.assertIsNone(find(image, "pink", covered=True))

    def test_drawn_ball_under_a_finger(self):
        for color, paint in COLORS.items():
            image = cv2.circle(picture(), (300, 240), 58, paint, -1)
            full = find(image, color)
            cv2.fillPoly(image, [np.array([(290, 215), (640, 250), (640, 480), (330, 300)])], GREY)
            self.assertIsNone(find(image, color), color)
            ball = find(image, color, covered=True)
            self.assertLess(np.hypot(ball.x - full.x, ball.y - full.y), 6, color)

    def test_not_a_ball(self):
        """缺的那一块不是手指，或者形状不是圆，就不能当成球。"""
        half = cv2.circle(picture(), (300, 240), 58, COLORS["blue"], -1)
        half[215:, 290:] = 30  # 缺口里是黑色桌垫
        box = picture()
        box[180:300, 240:360] = COLORS["blue"]
        cv2.fillPoly(box, [np.array([(300, 180), (360, 180), (360, 300)])], GREY)
        small = cv2.circle(picture(), (300, 240), 32, COLORS["blue"], -1)
        cv2.rectangle(small, (300, 240), (400, 300), GREY, -1)
        edge = cv2.circle(picture(), (300, 470), 58, COLORS["blue"], -1)
        strip = picture()
        strip[200:260, 100:400] = COLORS["blue"]
        for name, image in {"half": half, "corner": box, "small": small, "edge": edge, "strip": strip, "finger": np.full((480, 640, 3), 200, np.uint8)}.items():
            found = find(image, "blue", covered=True)
            self.assertEqual(found, find(image, "blue"), name)


if __name__ == "__main__":
    unittest.main()
