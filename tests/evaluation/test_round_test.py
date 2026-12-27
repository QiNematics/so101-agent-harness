"""成功率测试：摆法、读日志、怎么数。不碰手臂和相机。"""

import json
import sys
import tempfile
import unittest
from collections import Counter
from itertools import permutations
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parents[2] / "scripts/evaluation/round_test"
sys.path.insert(0, str(HERE))
import round_test as r  # noqa: E402

PLAN = json.loads(r.PLAN.read_text())
ROUNDS = {k: v for k, v in PLAN["layouts"].items() if k != r.PRACTICE}


def row(name="1", inside="粉蓝绿", tries=(1, 1, 1), **more):
    balls = {n: "在盒子里" if n[0] in inside else "不在" for n in r.NAMES.values()}
    counts = {f"{n}次数": str(k) for n, k in zip(r.NAMES.values(), tries, strict=True)}
    return {"轮": name, "叫人": "", "人停下": "否", "碰过": "没有", "原因类别": "", "原因": "", "备注": "", "秒": "100"} | balls | counts | more


class Plan(unittest.TestCase):
    def test_layouts(self):
        self.assertEqual(len(ROUNDS), 10)
        for v in PLAN["layouts"].values():
            p = np.array(list(v["balls_cm"].values()))
            self.assertGreaterEqual(min(np.linalg.norm(p[a] - p[b]) for a, b in ((0, 1), (0, 2), (1, 2))), 6)
            self.assertGreaterEqual(v["nearest_known_layout_cm"], 1.7)
        count = Counter((c, g) for v in ROUNDS.values() for c, g in v["region"].items())
        self.assertEqual(set(count.values()), {3, 4})

    def test_not_the_layouts_of_the_first_test(self):
        first = json.loads((HERE / "plan.json").read_text())["layouts"]
        old = np.array([list(v["balls_cm"].values()) for v in first.values()])
        for v in PLAN["layouts"].values():
            p = np.array(list(v["balls_cm"].values()))
            away = min(np.linalg.norm(o[list(q)] - p, axis=1).mean() for o in old for q in permutations(range(3)))
            self.assertGreaterEqual(away, 1.7)


class Counting(unittest.TestCase):
    def test_qi_rules(self):
        self.assertEqual(r.verdict(row()), r.WIN)
        self.assertEqual(r.verdict(row(tries=(1, 3, 1))), r.WIN)  # 重试后放进去也算
        self.assertEqual(r.verdict(row(inside="粉", 叫人="看不清", 原因类别=r.SYSTEM)), r.LOSS)
        self.assertEqual(r.verdict(row(inside="粉", 原因类别=r.CAMERA)), r.LOSS)
        self.assertEqual(r.verdict(row(inside="粉", 原因类别=r.OUTSIDE)), r.REDO)
        self.assertEqual(r.verdict(row(碰过="不小心碰到", 原因类别=r.OUTSIDE)), r.REDO)  # 碰到了，成功也要重做
        self.assertEqual(r.verdict(row(碰过="故意帮忙")), r.LOSS)

    def test_other_settings(self):
        with mock.patch.multiple(r.rules, ROUND_SUCCESS="一次收完", ASKING="单独算", ACCIDENT="不算", CAMERA_LOST="算意外"):
            self.assertEqual(r.verdict(row(tries=(1, 3, 1))), r.LOSS)
            self.assertEqual(r.verdict(row(inside="粉", 叫人="看不清", 原因类别=r.SYSTEM)), r.ASKED)
            self.assertEqual(r.verdict(row(inside="粉", 原因类别=r.CAMERA)), r.LEFT_OUT)

    def test_summary(self):
        rows = [row(str(k)) for k in range(1, 8)]
        rows += [row("8", tries=(2, 1, 1)), row("9", inside="粉", 原因类别=r.OUTSIDE, 备注="猫"), row("9")]
        rows += [row("10", inside="粉", tries=(1, 4, 0), 叫人="没夹住", 原因类别=r.SYSTEM)]
        with mock.patch.object(r, "read", return_value=rows[:-1]):
            text = r.summary(PLAN, Path())
            self.assertIn("做完 9/10 轮", text)
            self.assertNotIn("整轮成功", text)
        with mock.patch.object(r, "read", return_value=rows):
            text = r.summary(PLAN, Path())
        for part in ("重做 1 次", "猫", "整轮成功：9/10", "球在盒子里：28/30", "第一次就成功：27 个；重试救回来：1 个",
                     "没有收好：2 个，其中还没轮到的 1 个", "停下来叫人：1 轮", "粉球 10/10，蓝球 9/10，绿球 9/10"):  # fmt: skip
            self.assertIn(part, text)

    def test_settings_must_be_known(self):
        with mock.patch.object(r.rules, "ASKING", "随便"), self.assertRaises(SystemExit):
            r.check_rules()


class Log(unittest.TestCase):
    def facts(self, *lines, tail=""):
        with tempfile.TemporaryDirectory() as d:
            text = "\n".join(json.dumps({"time": 100 + k, **x}) for k, x in enumerate(lines))
            (Path(d) / "log.jsonl").write_text(text + "\n" + tail)
            return r.facts(Path(d))

    def test_arm_never_moved(self):
        self.assertIsNone(self.facts({"start": ["pink"]}))

    def test_power_cut(self):
        home = {"tool": "go_home", "status": "ok", "scene": None, "seconds": 1}
        pick = {"tool": "pick_and_place", "status": "ok", "scene": {"pink": "in_box", "blue": "on_mat", "green": "on_mat"}, "seconds": 30}
        seen = self.facts({"start": []}, home, pick, home, tail='{"time": 1')
        self.assertFalse(seen["finished"])
        self.assertEqual(seen["tries"], {"pink": 1, "blue": 0, "green": 0})
        self.assertEqual(seen["places"]["pink"], "in_box")


class Pressed(unittest.TestCase):
    def test_one_pressed_and_saved(self):
        import pressed
        from robot.grasp_check.guard import LINK

        joints, usual = [-9.8, 55.7, -51.2, 74.4, -87.9, 22.3], LINK["target_px"]
        plan = {"check": "closing planned", "time": 0, "joints": joints}
        pick = {"tool": "pick_and_place", "status": "ok"}
        lines = [plan | {"spot": usual}, pick, plan | {"spot": [usual[0], usual[1] + 85]}, {"check": "UP"}, plan | {"spot": usual}, pick,
                 plan | {"spot": None}, pick | {"status": "failed"}]  # fmt: skip
        pink, blue, green = pressed.tries(lines)
        self.assertLess(abs(pink["off"]), 0.01)
        self.assertGreater(blue["off"], pressed.PRESSED_CM)
        self.assertTrue(blue["moved"] and blue["ok"] and not pink["moved"])
        self.assertEqual((green["color"], green["off"], green["ok"]), ("green", None, False))


@unittest.skipUnless((Path.home() / "three_balls/mark").exists(), "要用仓库外面的模型")
class Frozen(unittest.TestCase):
    def test_any_change_is_noticed(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "freeze.json"
            with mock.patch.object(r, "FREEZE", file):
                with self.assertRaises(SystemExit):
                    r.still_frozen()
                now = r.prints()
                for part in ("src/agent/retry.py", "my_rule.py", "rules.py", "plan_3.json", "model.safetensors", "formal/place.py"):
                    self.assertTrue(any(k.endswith(part) for k in now), part)
                file.write_text(json.dumps({"sha256": now}))
                r.still_frozen()
                file.write_text(json.dumps({"sha256": now | {next(iter(now)): "x"}}))
                with self.assertRaises(SystemExit):
                    r.still_frozen()


if __name__ == "__main__":
    unittest.main()
