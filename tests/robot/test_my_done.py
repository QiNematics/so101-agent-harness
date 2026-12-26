"""is_done 的测试，六种情况都是 Qi 写的，抄自 ~/projects/practice/test_is_done.py，只改成了 unittest 的写法。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from robot.my_done import is_done  # noqa: E402

GOOD = {"ball_in_box": True, "arm_away": True}
ARM_STILL_THERE = {"ball_in_box": True, "arm_away": False}
NO_BALL = {"ball_in_box": False, "arm_away": True}


class IsDone(unittest.TestCase):
    def test_three_good_frames(self):
        assert is_done([GOOD, GOOD, GOOD]) is True

    def test_only_two_frames(self):
        assert is_done([GOOD, GOOD]) is False

    def test_no_frames(self):
        assert is_done([]) is False

    def test_last_frame_bad(self):
        assert is_done([GOOD, GOOD, GOOD, NO_BALL]) is False

    def test_old_bad_frame_is_ignored(self):
        assert is_done([NO_BALL, GOOD, GOOD, GOOD]) is True

    def test_arm_still_over_box(self):
        assert is_done([GOOD, GOOD, ARM_STILL_THERE]) is False


if __name__ == "__main__":
    unittest.main()
