import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/evaluation/closings"))
from my_count import count_held  # noqa: E402


class CountHeld(unittest.TestCase):
    """Qi 写的 my_count.py。还没写时跳过。"""

    def test_count(self):
        some = [{"x": 480, "held": True}, {"x": 505, "held": True}, {"x": 506, "held": False}, {"x": 517, "held": True}]
        if count_held(some, 0, 640) is None:
            self.skipTest("count_held 还没有写")
        self.assertEqual(count_held(some, 0, 640), (3, 4))
        self.assertEqual(count_held(some, 505, 520), (1, 2), "505 不算在里面，517 算")
        self.assertEqual(count_held(some, 480, 505), (1, 1), "480 不算，505 算")
        self.assertEqual(count_held([], 0, 640), (0, 0))


if __name__ == "__main__":
    unittest.main()
