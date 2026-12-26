"""合拢前检查接到 Agent 上以后：模拟的手臂，盒子里已经有一个粉球，要收蓝球。"""

import hashlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agent.planner import put_away  # noqa: E402
from agent.results import Color, Reason  # noqa: E402
from agent.retry import RetryRules  # noqa: E402
from agent.tools import BallTools, Config  # noqa: E402
from perception.balls import FrontCamera  # noqa: E402
from robot import checked_grasp, marked_act  # noqa: E402
from robot.checked_grasp import GraspCheck  # noqa: E402
from robot.grasp_check.guard import LINK, Tick  # noqa: E402
from robot.marked_act import REFUSALS, MarkedAct, use_mark_code  # noqa: E402
from robot.so101 import So101Arm, bgr_grabber  # noqa: E402
from tests.agent.fakes import FakeClock  # noqa: E402

MARK = Path.home() / "three_balls/mark"
FRONT = None


def setUpModule():
    global FRONT
    if not (MARK / "marker.py").exists():
        raise unittest.SkipTest("这台电脑上没有 ~/three_balls")
    from tests.robot.world import front_pictures

    use_mark_code(MARK)
    FRONT = front_pictures()


class Agent(unittest.TestCase):
    def run_agent(self, rules=RetryRules(), check=True, on_note=lambda w, name: None, allow=None, misses=(), **world):
        from tests.robot.world import World

        self.world = w = World(FRONT, **world)
        self.notes, self.texts, home = [], [], tuple(w.arm.joints)
        misses = list(misses)
        self.home = np.array(home)

        def note(name, **facts):
            self.notes.append((name, facts))
            on_note(w, name)

        def make_check(home, restart):
            return GraspCheck(home, restart, self.texts.append, note, allow, bool(misses and misses.pop(0)))

        arm, self.clock = So101Arm(w), FakeClock()
        self.tools = BallTools(
            arm, FrontCamera(bgr_grabber(w)), MarkedAct(arm, w, w, home, make_check=make_check if check else None),
            Config(home=home, home_tolerance=8.0, home_gripper=0.0, pick_timeout=90.0), clock=self.clock,
        )  # fmt: skip
        self.report = put_away(self.tools, [Color.BLUE], rules, my_rule=None)
        self.picks = [r for r in self.report.calls if r.tool == "pick_and_place"]
        return self.report

    def names(self):
        return [n for n, _ in self.notes]

    def assert_at_home(self):
        self.assertLess(np.abs(self.world.arm.joints - self.home).max(), 8.0)

    def test_a_good_grasp_is_not_changed(self):
        self.assertTrue(self.run_agent().done, self.report)
        self.assertEqual((self.world.closings, self.world.plans), (["held"], ["start"]))
        self.assertNotIn("MOVE", self.names())

    def test_a_ball_ahead_of_the_fingers(self):
        self.assertTrue(self.run_agent(offsets=[(1.8, 0)]).done, self.report)
        self.assertEqual(self.world.closings, ["held"])
        self.assertIn("MOVE", self.names())
        self.assertEqual(self.report.tries[Color.BLUE], 1)
        self.assertFalse(self.run_agent(RetryRules(max_tries=1), check=False, offsets=[(1.8, 0)]).done)

    def test_a_finger_in_the_way_goes_over_the_ball(self):
        self.assertTrue(self.run_agent(offsets=[(0.5, 2.6)]).done, (self.report, self.texts))
        self.assertIn("OVER", self.names())
        self.assertEqual(self.world.closings, ["held"])

    def test_a_finger_on_the_ball(self):
        """成功率测试第 7 轮：手指压在球上，盖住一部分。以前认不出，停下叫人；现在走球上方，夹住。"""
        from tests.robot.world import offset_seen_at

        place = [offset_seen_at((450, 300))]
        self.assertTrue(self.run_agent(offsets=place, finger=True).done, (self.report, self.texts))
        self.assertIn("OVER", self.names())
        self.assertEqual((self.world.closings, self.report.tries[Color.BLUE]), (["held"], 1))
        with mock.patch.object(marked_act, "OPEN", 99):  # 以前的认法
            self.run_agent(offsets=place, finger=True)
        self.assertEqual(self.picks[-1].reason, Reason.CHECK_STOPPED, self.texts)

    def test_a_ball_too_deep_between_the_fingers(self):
        from tests.robot.world import offset_seen_at

        for x, moves in ((490, False), (500, True)):
            with self.subTest(x):
                self.assertTrue(self.run_agent(offsets=[offset_seen_at((x, 222))]).done, (self.report, self.texts))
                self.assertEqual("MOVE" in self.names(), moves)

    def test_a_model_that_does_not_start(self):
        """第 2 次测试第 5 轮：模型停在球旁边。10 秒就结束这一次，下一次先抬高手臂。"""
        self.assertTrue(self.run_agent(hovers=True).done, (self.report, self.texts))
        self.assertEqual([r.reason for r in self.picks], [Reason.STUCK, None])
        self.assertLess(self.picks[0].seconds, 12)
        self.assertEqual(self.world.closings, ["held"])
        with mock.patch.object(marked_act._Motion, "LIFT_DEG", 0.0):  # 不抬高就一直是同样的结果，用完次数叫人
            self.run_agent(hovers=True)
        self.assertEqual([r.reason for r in self.picks][:2], [Reason.STUCK, Reason.NOT_GRASPED])
        self.assertFalse(self.report.done)

    def test_step_mode_asks_before_the_arm_goes_up(self):
        asked = []
        report = self.run_agent(hovers=True, allow=lambda words: asked.append(words) or len(asked) > 40)
        self.assertTrue(report.done, (report, self.texts))
        self.assertIn("抬高", asked[0])
        self.assertIn("LIFT FIRST", self.names())

    def test_qi_rule_ends_a_placement_the_old_one_misses(self):
        """第 2 次测试第 7 轮：没有关节离开起始姿势超过 40 度，以前的办法永远说没有收完。"""
        with mock.patch.object(marked_act.Finished, "AWAY", 999):
            self.assertTrue(self.run_agent().done, (self.report, self.texts))
            self.assertIn("is_done", self.names())
            with mock.patch.object(marked_act, "is_done", return_value=None):
                self.assertFalse(self.run_agent().done)
        self.assertEqual(self.picks[-1].reason, Reason.TIMEOUT)

    def test_what_is_done_gets(self):
        """每帧两项都对，返回 True 就结束。这里只数次数，不是 Qi 要写的规则。"""
        seen, stop_at = [], [None]
        with mock.patch.object(marked_act, "is_done", side_effect=lambda f: seen.append(list(f)) or len(seen) == stop_at[0]):
            self.assertTrue(self.run_agent().done, self.report)
            usual, early, last = self.picks[0].seconds, seen[0], seen[-1]
            stop_at[0] = 5 + next(n for n, f in enumerate(seen) if f[-1] == {"ball_in_box": True, "arm_away": True})
            seen.clear()
            self.assertTrue(self.run_agent().done, self.report)
            self.assertEqual(len(seen), stop_at[0])
        self.assertEqual(early, [{"ball_in_box": False, "arm_away": False}])
        self.assertEqual(last[-1], {"ball_in_box": True, "arm_away": True})
        self.assertLessEqual(max(map(len, seen)), marked_act._Motion.DONE_FRAMES)
        self.assertLess(self.picks[0].seconds, usual)

    def test_a_really_empty_closing_starts_again_with_a_new_look(self):
        """夹空，球还滚开了一点。Agent 只重试一次，由规划器决定；模型每次都看不到盒子里的粉球。"""
        looks = []
        with mock.patch.object(marked_act, "EmptyBox", side_effect=lambda f, real=marked_act.EmptyBox: looks.append(real(f)) or looks[-1]):
            self.run_agent(offsets=[(0, 0), (1.5, -0.5)], slips=1)
        self.assertTrue(self.report.done, (self.report, self.texts))
        self.assertEqual(self.world.closings, ["empty", "held"])
        self.assertEqual([r.reason for r in self.picks], [Reason.NOT_GRASPED, None])
        self.assertEqual([len(x.balls) for x in looks], [1, 1])  # 每次都重新找到那个粉球并抹掉
        self.assertNotIn("LOOK", self.names())  # 检查程序没有自己重试

    def test_the_model_never_sees_the_ball_in_the_box(self):
        from marker import mark_front

        self.run_agent(slips=1)
        from look import examine
        from robot.empty_box import EmptyBox

        target, first = examine(FRONT[0][:15], "blue").target, FRONT[0][0]
        spot = EmptyBox(FRONT[0][:15]).balls[0][0] > 0
        filmed = mark_front(first, target)[spot].mean()
        # 第一次夹空以前的画面，和重试以后、放下蓝球以前的画面
        starts = [n for n, p in enumerate(self.world.front_seen[:-300]) if n % 50 == 0]
        for n in starts:
            self.assertGreater(abs(self.world.front_seen[n][spot].mean() - filmed), 3, n)

    def test_missing_on_purpose_touches_nothing_and_is_retried(self):
        """球在手指之间、前面、手指挡着三种情况：第一次都真的夹空，球没有动，第二次夹住。"""
        for offset in [(0, 0), (1.8, 0), (0.5, 2.6)]:
            with self.subTest(offset):
                closed = []

                def look(w, name):
                    if name == "grasped?":
                        closed.append((w.ball.copy(), w.held, w.gripper))

                self.run_agent(offsets=[offset], misses=[True], on_note=look)
                self.assertTrue(self.report.done, (self.report, self.texts))
                self.assertEqual([r.reason for r in self.picks], [Reason.NOT_GRASPED, None])
                self.assertEqual([held for _, held, _ in closed], [False, True])
                self.assertLess(closed[0][2], 2.0)  # 夹爪真的合到底了
                self.assertEqual(self.world.closings, ["held"])  # 在桌面上只合过一次
                self.assertEqual(np.abs(closed[0][0] - closed[1][0]).max(), 0.0)
                self.assertIn("在球上方故意夹空", "".join(self.texts))

    def test_empty_until_a_person_is_asked(self):
        self.run_agent(slips=99)
        self.assertEqual(self.world.closings, ["empty"] * 4)
        self.assertIn("试了 4 次", self.report.help)
        self.assert_at_home()
        self.assertFalse(self.tools._stopped.is_set())

    def test_the_wrist_camera_loses_the_ball(self):
        def hide(w, name):
            w.hidden |= name == "SETTLE"

        self.run_agent(offsets=[(1.8, 0)], on_note=hide)
        self.assertEqual([r.reason for r in self.picks], [Reason.CHECK_STOPPED])
        self.assertIn("看不到球", self.report.help)
        self.assertEqual(self.world.closings, [])
        self.assertTrue(self.tools._stopped.is_set())  # 停在原处，等人

    def test_a_sudden_load_stops(self):
        def push(w, name):
            w.extra_load = 45.0 if name == "DOWN" else w.extra_load

        self.run_agent(offsets=[(0.5, 2.6)], on_note=push)
        self.assertEqual([r.reason for r in self.picks], [Reason.CHECK_STOPPED])
        self.assertIn("负载", self.report.help)

    def test_a_step_waits_for_the_person(self):
        asked = []

        def allow(words):
            asked.append((words, len(self.world.sent)))
            return len(asked) % 60 == 0  # 第 60 次询问才放行，大约 2 秒

        self.assertTrue(self.run_agent(offsets=[(1.8, 0)], allow=allow).done)
        first = [n for w, n in asked if w == asked[0][0]]
        waiting = np.array(self.world.sent[first[0] : first[-1]])
        self.assertEqual(np.ptp(waiting, axis=0).max(), 0.0)

    def test_steps_stay_small(self):
        """检查动手臂时，两拍之间的目标不会突跳。"""
        self.run_agent(offsets=[(0.5, 2.6), (1.5, 0)], slips=1)
        jumps = np.abs(np.diff(np.array(self.world.sent)[:, :5], axis=0)).max(0)
        self.assertLess(jumps.max(), 10.0, jumps)


class Verdict(unittest.TestCase):
    """夹住还是夹空。数字来自真机录像：（夹爪读数，球在腕部画面里的位置）。"""

    def verdict(self, reading, spot):
        check = GraspCheck((0, 25, 7, 64, -90), lambda: None)
        check.readings.extend([reading] * 8)
        check._judge(np.zeros(6), Tick(np.zeros(6), lambda: spot, True, 0.0), by_policy=True)
        return check.state != "OPEN"

    def test_recorded_cases(self):
        for empty in [(1.52, None), (1.59, (372, 320)), (1.52, (379, 283)), (2.63, (353, 308)), (2.28, (560, 290))]:
            self.assertFalse(self.verdict(*empty), empty)
        for held in [(4.6, (486, 278)), (5.08, None), (3.11, (430, 280)), (3.32, (538, 288)), (3.04, (430, 282))]:
            self.assertTrue(self.verdict(*held), held)


class Details(unittest.TestCase):
    def test_limits_ask_and_the_rest_may_retry(self):
        for why, reason in [("球离得远，球在没有录过的地方", Reason.AT_LIMIT), ("再往前就会太低", Reason.AT_LIMIT),
                            ("往前挪了，画面里球却没有靠近", Reason.NOT_ALIGNED)]:  # fmt: skip
            check = GraspCheck((0, 25, 7, 64, -90), lambda: None)
            now = Tick([0, 25, 7, 64, -90, 20], lambda: None, True, 0.0)
            check._again(why, now)
            check.start, check.ticks = check.home, 200
            check._home(None, now)
            self.assertEqual(check.failure[0], reason, why)

    def test_the_words_still_match(self):
        """按中文说明分类，所以原程序里的话变了要能发现。"""
        look, guard = (MARK / "look.py").read_text(), Path(checked_grasp.g.__file__).read_text()
        for words in REFUSALS:
            self.assertIn(words, look)
        for words in checked_grasp.LIMITS:
            self.assertIn(words, guard)

    def test_the_copied_check_is_the_frozen_one(self):
        """和 72 次对比测试用的是同一份程序，只差一行 import。"""
        text = Path(checked_grasp.g.__file__).read_text().replace("from .arm import", "from arm import")
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), "d62e622bc53430428fd08ce8472e9e2523ae547695f5d21c1b63ab4e04df39ff")
        self.assertEqual(len(LINK["grasps"]), 185)


if __name__ == "__main__":
    unittest.main()
