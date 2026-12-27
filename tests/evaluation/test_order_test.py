"""大模型测试：指令和摆法、怎么算成功、读日志。不碰手臂和相机，不用额度。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2] / "scripts/evaluation"
sys.path.insert(0, str(HERE / "order_test"))
import order_rules as rules  # noqa: E402
import order_test as o  # noqa: E402

PLAN = o.load()
CASES = PLAN["orders"]
NEW = {"外来的意外", "额度用完"}


def row(case, boxed="", **more):
    boxed = boxed.split()
    inside = {*boxed, *case.get("start", [])}
    places = {c: "in_box" if c in inside else "on_mat" for c in o.NAMES}
    return places | {"目标": " ".join(boxed), "先后": " ".join(boxed), "做完": "是" if boxed else "否", "手臂动过": "是" if boxed else "否",
                     "叫人": "", "人停下": "否", "大模型说": "好", "碰过": "没有", "原因类别": ""} | more  # fmt: skip


class Plan(unittest.TestCase):
    def test_orders_are_new_and_clear(self):
        old = {c["order"] for c in json.loads((HERE / "planner_test/cases.json").read_text())["cases"]}
        self.assertEqual(len(CASES), 11)
        for name, case in CASES.items():
            self.assertNotEqual("wanted" in case, "wanted_count" in case)
            self.assertFalse(set(case.get("wanted", [])) & set(case.get("start", [])))
            for s in case.get("sequence", []):
                self.assertEqual(set(s), set(case["wanted"]))
            if name != o.PRACTICE:
                self.assertNotIn(case["order"], old)
            p = np.array(list(case["balls_cm"].values()))
            self.assertGreaterEqual(min(np.linalg.norm(a - b) for i, a in enumerate(p) for b in p[:i]), 6)


class Verdict(unittest.TestCase):
    def check(self, name, boxed="", **more):
        return rules.verdict(row(CASES[name], boxed, **more), CASES[name])

    def test_right(self):
        for name, boxed in (("1", "blue pink"), ("2", "pink blue"), ("3", ""), ("4", "green"), ("5", "green pink blue"), ("6", ""),
                            ("7", "green blue"), ("8", "green blue"), ("9", "pink green"), ("10", "pink green")):  # fmt: skip
            self.assertEqual(self.check(name, boxed), rules.WIN, name)

    def test_wrong(self):
        for name, boxed in (("1", "pink blue green"), ("1", "pink"), ("2", "blue pink"), ("3", "pink"), ("5", "blue pink green"),
                            ("7", "blue"), ("8", "blue green"), ("9", "pink"), ("9", "pink blue green"), ("10", "blue")):  # fmt: skip
            self.assertEqual(self.check(name, boxed), rules.LOSS, name)
        for more in ({"做完": "否"}, {"人停下": "是"}, {"碰过": "故意帮忙"}, {"green": "elsewhere"}, {"原因类别": "摄像头断开", "做完": "否"}):
            self.assertEqual(self.check("1", "pink blue", **more), rules.LOSS)
        for more in ({"手臂动过": "是"}, {"目标": "pink"}, {"大模型说": ""}):
            self.assertEqual(self.check("3", **more), rules.LOSS)

    def test_again(self):
        for kind in NEW:
            self.assertEqual(self.check("1", "pink", 原因类别=kind), rules.REDO)

    def test_quota_words(self):
        for text in ("You've hit your session limit · resets 3pm", "Claude AI usage limit reached", "You're out of extra usage"):
            self.assertTrue(o.QUOTA.search(text), text)
        for text in ("claude 没有回答：", "超时", "蓝球试了 4 次"):
            self.assertFalse(o.QUOTA.search(text), text)


class Facts(unittest.TestCase):
    def read(self, *lines):
        run = Path(tempfile.mkdtemp())
        (run / "log.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + '\n{"time": 9, "to')
        return o.facts(run)

    def test_question(self):
        seen = self.read({"time": 1, "start": []}, {"time": 5, "llm": "哪个球？", "calls": [], "tokens": [10, 5]},
                         {"time": 5, "goal": [], "said": "哪个球？"}, {"time": 5, "places": {"pink": "unknown"}, "tries": {}, "help": "哪个球？", "done": False})  # fmt: skip
        self.assertEqual((seen["moved"], seen["goal"], seen["said"], seen["tokens"]), (False, [], "哪个球？", 15))
        self.assertIsNone(self.read({"time": 1, "start": []}))

    def test_cut_off(self):
        scene = {"pink": "on_mat", "blue": "on_mat", "green": "on_mat"}
        seen = self.read(
            {"time": 1, "llm": "", "calls": [["set_goal", {"collect": ["pink"]}]], "tokens": [1, 1]},
            {"time": 2, "tool": "observe", "status": "ok", "scene": scene, "seconds": 0},
            {"time": 3, "tool": "go_home", "status": "rejected", "scene": None, "seconds": 0},
        )
        self.assertEqual((seen["moved"], seen["goal"], seen["done"], seen["help"]), (False, ["pink"], False, "中途断掉"))


if __name__ == "__main__":
    unittest.main()
