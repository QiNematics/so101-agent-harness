"""规划器的测试：在一个假的桌面上跑完整的循环。"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agent.interfaces import SkillRefused  # noqa: E402
from agent.planner import put_away  # noqa: E402
from agent.results import Color, Place, Reason  # noqa: E402
from agent.tools import BallTools  # noqa: E402
from tests.agent.fakes import FakeArm, FakeCamera, FakeClock, FakeSkill  # noqa: E402

BLUE, GREEN, PINK = Color.BLUE, Color.GREEN, Color.PINK


class Table:
    """假的桌面。outcomes 是每次抓球依次发生的事，用完以后都成功。"""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.real = {c: Place.ON_MAT for c in Color}  # 球真正在哪里
        self.arm, self.camera, self.picked = FakeArm(), FakeCamera(), []
        self.tools = BallTools(self.arm, self.camera, self, clock=FakeClock())

    def start(self, color):
        self.picked.append(color)
        what = self.outcomes.pop(0) if self.outcomes else "ok"
        self.camera.scene = dict(self.real)

        if what == "refuse":
            raise SkillRefused("离另一个球太近")

        def act():
            if what == "ok":
                self.move(color)
            elif what == "unclear":  # 其实进了盒子，但这一次没看清
                self.move(color)
                self.camera.scene[color] = Place.UNKNOWN
            elif what == "drop":
                self.arm.holding = True
            elif what == "stuck_in_gripper":
                self.arm.holding = True
            elif what == "crash":
                raise ValueError("模型出错")
            elif isinstance(what, Color):  # 拿了另一个球
                self.move(what)

        def after():
            if what == "drop":
                self.arm.holding = False

        return FakeSkill(act, after, endless=what == "timeout").start(color)

    def move(self, color):
        self.real[color] = self.camera.scene[color] = Place.IN_BOX


class PutAway(unittest.TestCase):
    def run_table(self, *outcomes, colors=(BLUE,), **options):
        self.table = Table(*outcomes)
        return put_away(self.table.tools, colors, **options)

    def test_a_refused_ball_waits_until_the_others_are_gone(self):
        r = self.run_table("refuse", "ok", "ok", colors=(PINK, BLUE))
        self.assertTrue(r.done)
        self.assertEqual(self.table.picked, [PINK, BLUE, PINK])
        self.assertEqual(r.tries, {PINK: 1, BLUE: 1})

    def test_asks_for_help_when_nothing_changes(self):
        r = self.run_table("ok", "refuse", "refuse", "refuse", "refuse", colors=(BLUE, PINK))
        self.assertIn("离另一个球太近", r.help)
        self.assertEqual(self.table.picked, [BLUE, PINK, PINK, PINK])
        self.assertEqual(r.confirmed, {BLUE})
        self.assertEqual(r.calls[-2].tool, "go_home")

    def test_only_the_named_ball_moves(self):
        report = self.run_table()
        self.assertTrue(report.done)
        self.assertEqual(self.table.real, {BLUE: Place.IN_BOX, GREEN: Place.ON_MAT, PINK: Place.ON_MAT})

    def test_all_three(self):
        report = self.run_table(colors=list(Color))
        self.assertTrue(report.done)
        self.assertEqual(self.table.picked, list(Color))

    def test_retries_after_each_kind_of_miss(self):
        for miss in ("miss", "drop", "timeout"):
            with self.subTest(miss):
                report = self.run_table(miss, miss)
                self.assertTrue(report.done)
                self.assertEqual(report.tries[BLUE], 3)

    def test_gives_up_after_three_tries_and_goes_on(self):
        report = self.run_table("miss", "miss", "miss", colors=(BLUE, GREEN))
        self.assertFalse(report.done)
        self.assertEqual(report.places, {BLUE: Place.ON_MAT, GREEN: Place.IN_BOX})
        self.assertEqual(self.table.picked, [BLUE] * 3 + [GREEN])

    def test_one_try_is_the_fixed_sequence(self):
        report = self.run_table("miss", max_tries=1)
        self.assertEqual((report.done, len(self.table.picked)), (False, 1))

    def test_unclear_result_is_checked_again(self):
        """没看清时再调用一次；画面清楚后发现球已经在盒子里，就不会再抓。"""
        self.table = table = Table("unclear")
        original = table.tools.go_home

        def go_home():
            table.camera.scene = dict(table.real)
            return original()

        table.tools.go_home = go_home
        self.assertTrue(put_away(table.tools, [BLUE]).done)
        self.assertEqual(table.picked, [BLUE])

    def test_restart_skips_balls_already_in_the_box(self):
        self.run_table(colors=[BLUE])
        self.assertTrue(put_away(self.table.tools, list(Color)).done)
        self.assertEqual(self.table.picked.count(BLUE), 1)

    def test_wrong_ball(self):
        report = self.run_table(GREEN)  # 绿球没有让它收
        self.assertIn(Reason.WRONG_BALL.value, report.help)
        self.assertEqual(self.table.picked, [BLUE])
        report = self.run_table(GREEN, colors=(BLUE, GREEN))  # 绿球本来也要收
        self.assertTrue(report.done)
        self.assertEqual(self.table.picked, [BLUE, BLUE])

    def test_asks_for_help(self):
        for what, reason in [
            ("crash", Reason.SKILL_ERROR),
            ("stuck_in_gripper", Reason.GRIPPER_NOT_EMPTY),
        ]:
            with self.subTest(what):
                report = self.run_table(what, colors=(BLUE, GREEN))
                self.assertIn(reason.value, report.help)
                self.assertFalse(report.done)
                self.assertEqual(self.table.picked, [BLUE])  # 没有继续去抓绿球

    def test_does_not_move_after_stop(self):
        self.table = Table()
        self.table.tools.stop()
        report = put_away(self.table.tools, [BLUE])
        self.assertIn(Reason.STOPPED.value, report.help)
        self.assertEqual(self.table.arm.sent, [])

    def test_random_failures_never_give_a_false_success(self):
        kinds = ["ok", "miss", "drop", "timeout", "unclear", "stuck_in_gripper", "crash", *Color]
        for seed in range(300):
            rng = random.Random(seed)
            report = self.run_table(*rng.choices(kinds, k=9), colors=list(Color))
            self.assertLessEqual(len(self.table.picked), 9)
            if report.done:
                self.assertEqual(set(self.table.real.values()), {Place.IN_BOX}, seed)


if __name__ == "__main__":
    unittest.main()
