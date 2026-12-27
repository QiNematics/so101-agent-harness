"""大模型规划器的测试：假的模型照剧本回答，假的桌面，真的四个工具。不联网。"""

import json
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/evaluation/planner_test")]

from agent.llm import Call, Reply  # noqa: E402
from agent.llm_planner import TOOLS, Limits, follow, goal_problem  # noqa: E402
from agent.results import Color, Place, Reason  # noqa: E402
from agent.retry import Next, RetryRules  # noqa: E402
from tests.agent.test_planner import Table  # noqa: E402

BLUE, GREEN, PINK = Color.BLUE, Color.GREEN, Color.PINK


def do(*calls, text=""):
    """一次回答。写法：do("go_home", ("pick_and_place", {"color": "blue"}))"""
    pairs = [c if isinstance(c, tuple) else (c, {}) for c in calls]
    return Reply(text, tuple(Call(f"c{i}", n, a) for i, (n, a) in enumerate(pairs)), 100, 10)


def goal(*colors):
    return "set_goal", {"collect": [c.value for c in colors]}


def pick(color):
    return do("go_home", ("pick_and_place", {"color": color.value}))


class Script:
    """照剧本回答的模型。剧本里也可以放异常，或者一个看对话再回答的函数。"""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def reply(self, system, turns, tools):
        self.seen.append(turns)
        answer = self.replies.pop(0)
        if callable(answer):
            answer = answer(turns)
        if isinstance(answer, Exception):
            raise answer
        return answer


class LlmPlanner(unittest.TestCase):
    def run_script(self, *replies, outcomes=(), order="", **options):
        self.table, self.model = Table(*outcomes), Script(*replies)
        return follow(order, self.table.tools, self.model, **options)

    def results(self):
        return [r for t in self.model.seen[-1] for _, r in t.results]

    def test_leaves_one_ball_and_checks_the_end_itself(self):
        r = self.run_script(do("observe"), do(goal(BLUE, GREEN)), pick(GREEN), pick(BLUE), do(text="收好了"), order="留下粉球")
        self.assertTrue(r.done)
        self.assertEqual(self.table.picked, [GREEN, BLUE])
        self.assertEqual(self.table.real[PINK], Place.ON_MAT)
        self.assertEqual((r.said, r.replies, r.tokens_in, r.tokens_out), ("收好了", 5, 500, 50))
        self.assertEqual(self.model.seen[0][0].user, "留下粉球")

    def test_says_done_too_early(self):
        r = self.run_script(do(goal(BLUE, GREEN)), pick(BLUE), do(text="都收好了"))
        self.assertFalse(r.done)
        self.assertIn("green 还在垫子上", r.help)

    def test_asks_instead_of_moving(self):
        r = self.run_script(do(text="你要收哪个球？"))
        self.assertEqual((r.done, r.help, self.table.arm.sent), (False, "你要收哪个球？", []))

    def test_a_ball_outside_the_goal_is_never_touched(self):
        r = self.run_script(do(goal(BLUE)), pick(PINK), pick(PINK), pick(PINK))
        self.assertEqual(self.table.picked, [])
        self.assertIn("用错工具", r.help)

    def test_goal_first_and_only_once(self):
        r = self.run_script(pick(BLUE), do(goal(BLUE)), do(goal(BLUE, PINK)), pick(BLUE), do(text="好了"))
        self.assertTrue(r.done)
        self.assertEqual((r.goal, self.table.picked), ([BLUE], [BLUE]))

    def test_person_says_no_to_the_goal(self):
        asked = []
        r = self.run_script(do(goal(BLUE)), confirm=lambda g: asked.append(g))
        self.assertEqual((asked, self.table.arm.sent), ([[BLUE]], []))
        self.assertIn("没有同意", r.help)

    def test_after_a_miss_the_model_may_choose_another_ball(self):
        r = self.run_script(do(goal(BLUE, GREEN)), pick(BLUE), pick(GREEN), pick(BLUE), do(text="好了"), outcomes=["miss"])
        self.assertTrue(r.done)
        self.assertEqual(self.table.picked, [BLUE, GREEN, BLUE])
        self.assertIn(3, [x.get("tries_left") for x in self.results()])

    def test_the_number_of_tries_is_kept_by_the_program(self):
        r = self.run_script(do(goal(BLUE, GREEN)), *[pick(BLUE)] * 9, outcomes=["miss"] * 9)
        self.assertEqual((len(self.table.picked), r.tries[BLUE]), (4, 4))
        self.assertIn("试了 4 次", r.help)

    def test_switching_balls_does_not_reset_the_count(self):
        r = self.run_script(do(goal(BLUE, GREEN)), pick(BLUE), pick(BLUE), pick(GREEN), *[pick(BLUE)] * 9, outcomes=["miss", "miss", "ok"] + ["miss"] * 9)
        self.assertEqual((self.table.picked.count(BLUE), r.done), (4, False))

    def test_same_rules_as_before_about_asking(self):
        for what in ("outside", "too_close", "refuse", "timeout", "unclear", "crash", "stuck_in_gripper", PINK):
            with self.subTest(what):
                r = self.run_script(do(goal(BLUE, GREEN)), pick(BLUE), pick(GREEN), pick(BLUE), do(), outcomes=[what])
                self.assertTrue(r.help)
                self.assertNotIn(GREEN, self.table.picked)

    def test_the_setting_lets_other_balls_go_first(self):
        rules = RetryRules(refused={Reason.TOO_CLOSE: Next.LATER})
        script = do(goal(BLUE, GREEN)), pick(BLUE), pick(GREEN), pick(BLUE), do(text="好了")
        r = self.run_script(*script, outcomes=["too_close"], rules=rules)
        self.assertTrue(r.done)
        r = self.run_script(do(goal(BLUE, GREEN)), *[pick(BLUE)] * 9, outcomes=["too_close"] * 9, rules=rules)
        self.assertEqual((len(self.table.picked), r.tries[BLUE]), (3, 0))
        self.assertIn("离另一个球太近", r.help)

    def test_forgets_to_go_home(self):
        blue = ("pick_and_place", {"color": "blue"})
        r = self.run_script(do(goal(BLUE)), do("go_home", "observe"), do(blue), do(text="好了"))
        self.assertTrue(r.done)
        self.table.arm.joints = (40.0, 60.0, -20.0, 30.0, -89.5)
        r = follow("", self.table.tools, Script(do(goal(GREEN)), do(("pick_and_place", {"color": "green"})), do(text="")))
        self.assertFalse(r.done)
        self.assertNotIn(GREEN, self.table.picked)

    def test_calls_after_a_failed_one_are_skipped(self):
        both = do("go_home", ("pick_and_place", {"color": "blue"}), ("pick_and_place", {"color": "green"}))
        self.run_script(do(goal(BLUE, GREEN)), both, do(text="先到这里"), outcomes=["miss"])
        self.assertEqual(self.table.picked, [BLUE])
        self.assertEqual(self.results()[-1]["reason"], "skipped")

    def test_nonsense_calls(self):
        for bad in (("unlock", {}), ("move_joint", {"to": 3}), ("go_home", {"fast": True}), ("set_goal", {}), ("pick_and_place", {"color": "blue"})):
            r = self.run_script(*[do(bad)] * 5)
            self.assertIn("3 次用错工具", r.help, bad)
            self.assertEqual(self.table.arm.sent, [])
        for args in ({"collect": []}, {"collect": "blue"}, {"collect": ["red"]}, {"collect": ["blue", "blue"]}, {"collect": ["blue"], "x": 1}, {"collect": [["blue"]]}):
            self.assertTrue(goal_problem(args), args)
        self.assertNotIn("unlock", [t.name for t in TOOLS])

    def test_model_fails_or_does_not_answer(self):
        r = self.run_script(do(goal(BLUE)), ConnectionError("没有网络"))
        self.assertIn("没有网络", r.help)
        self.assertEqual(self.table.arm.sent, [])
        never = threading.Event()
        self.addCleanup(never.set)
        r = self.run_script(lambda turns: never.wait(5) and None, limits=Limits(wait=0.1))
        self.assertIn("没有回答", r.help)

    def test_goes_on_forever(self):
        r = self.run_script(*[do("observe")] * 9, limits=Limits(replies=5))
        self.assertIn("5 次还没有做完", r.help)

    def test_a_person_stops_it_while_the_model_is_thinking(self):
        def think(turns):
            self.table.tools.stop()
            threading.Event().wait(1)
            return pick(BLUE)

        r = self.run_script(do(goal(BLUE)), think)
        self.assertIn("由人解锁", r.help)
        self.assertEqual((self.table.picked, self.table.arm.sent), ([], []))

    def test_the_model_stops_it(self):
        r = self.run_script(do(goal(BLUE)), do("stop"), pick(BLUE))
        self.assertTrue(self.table.tools.stopped)
        self.assertEqual((self.table.picked, r.done), ([], False))


class Cases(unittest.TestCase):
    def test_file(self):
        for c in json.loads((ROOT / "scripts/evaluation/planner_test/cases.json").read_text())["cases"]:
            self.assertTrue(("wanted" in c) != ("wanted_count" in c), c)
            self.assertLessEqual({*c.get("wanted", []), *c.get("start", [])}, {x.value for x in Color})


class MyJudge(unittest.TestCase):
    """Qi 写的 scripts/evaluation/planner_test/my_judge.py。还没写时跳过。"""

    def test_every_ball_counts(self):
        from my_judge import right

        def end(pink, blue, green):
            return {"pink": pink, "blue": blue, "green": green}

        mat, box = "on_mat", "in_box"
        if right({"blue"}, end(mat, box, mat)) is None:
            self.skipTest("my_judge 还没有写")
        self.assertIs(right({"blue"}, end(mat, box, mat)), True)
        self.assertIs(right({"blue", "green"}, end(mat, box, box)), True)
        self.assertIs(right(set(), end(mat, mat, mat)), True, "什么都不该收，也什么都没收")
        self.assertIs(right({"blue", "green"}, end(mat, box, mat)), False, "少收了一个")
        self.assertIs(right({"blue", "green"}, end(box, box, box)), False, "多收了一个")
        self.assertIs(right({"blue"}, end(mat, "unknown", mat)), False, "看不清要收的球")
        self.assertIs(right({"blue"}, end("unknown", box, mat)), False, "看不清要留的球")


if __name__ == "__main__":
    unittest.main()
