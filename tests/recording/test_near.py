"""补录计划、对比计划、对比规则和“怎么下到球那里”的提醒。"""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

if not (Path.home() / "three_balls/mark").exists():
    raise unittest.SkipTest("要用仓库外面的录制和标球程序")
NEAR = Path(__file__).resolve().parents[2] / "scripts/recording/near"
sys.path.insert(0, str(NEAR))
import compare_rules as rules  # noqa: E402
import make_near_plan as maker  # noqa: E402
import record_near  # noqa: E402

PLAN, COMPARE = (json.loads((NEAR / f"plan_{n}.json").read_text()) for n in ("near", "compare"))
SETTING = json.loads((NEAR / "areas.json").read_text())


def pairs(near=(30, 30, 0, 0), far=(12, 12, 0, 0), cm=(0.6, 0.6)):
    """每种（两边都成、都成、只有新的成、只有旧的成）……用次数拼出 48 对。"""
    out = []
    for where, total, (_, both, new, old) in (("补录范围里", 36, near), ("别处", 12, far)):
        kinds = [(True, True)] * both + [(False, True)] * new + [(True, False)] * old
        kinds += [(False, False)] * (total - len(kinds))
        out += [{"where": where, "old": o, "new": n, "old_cm": cm[0], "new_cm": cm[1]} for o, n in kinds]
    return out


class Plans(unittest.TestCase):
    def test_recording_plan(self):
        rows = PLAN["episodes"]
        self.assertEqual(PLAN["areas"], SETTING["areas"], "改了 areas.json 以后要重做计划")
        self.assertEqual(Counter(r["area"] for r in rows), {a["name"]: a["episodes"] for a in SETTING["areas"]})
        self.assertEqual(set(Counter(r["color"] for r in rows).values()), {len(rows) // 3})
        self.assertEqual(sum(r["holdout"] for r in rows), sum(a["holdout"] for a in SETTING["areas"]))
        self.assertFalse(any(r["holdout"] for r in rows[: PLAN["check_after"]]))
        train = {r["layout"] for r in rows if not r["holdout"]}
        self.assertFalse(train & {r["layout"] for r in rows if r["holdout"]})  # 整个摆法一起留出
        area = {a["name"]: a for a in SETTING["areas"]}
        for r in rows:
            p, a = r["balls_cm"][r["color"]], area[r["area"]]
            self.assertTrue(maker.within(p, a["x"], a["y"]), r)
            for q in r["balls_cm"].values():
                self.assertTrue(maker.allowed(np.array(q)))
                self.assertFalse(maker.within(q, *(SETTING["gripper_rests"][k] for k in "xy")), r)
            self.assertTrue(maker.apart(np.array(list(r["balls_cm"].values()))), r)

    def test_the_recorder_accepts_every_episode(self):
        """录制程序启动时的那条检查，用真的两份计划。"""
        rx = record_near.rx
        names = ("FORMAL", "FORMAL_BALL_CM", "FORMAL_LAYOUT_CM", "Recorder", "banner")
        before = {n: getattr(rx, n) for n in names}
        try:
            record_near.prepare()
            self.assertGreaterEqual(maker.LAYOUT_CM, rx.FORMAL_LAYOUT_CM + record_near.rx.place.NEAR_CM)  # 摆偏了也不会被拒绝
            for n, r in enumerate(PLAN["episodes"], 1):
                self.assertFalse(maker.too_like(r["balls_cm"], COMPARE), n)
                self.assertIsNone(rx.like_formal(np.array([r["balls_cm"][c] for c in rx.NAMES])), n)
        finally:
            for n, v in before.items():
                setattr(rx, n, v)

    def test_compare_plan(self):
        rows = COMPARE["pairs"]
        self.assertEqual(Counter(r["where"] for r in rows), {"补录范围里": 36, "别处": 12})
        for where, half in (("补录范围里", 18), ("别处", 6)):
            self.assertEqual(sum(r["order"][0] == "old" for r in rows if r["where"] == where), half)
        for n in {r["place"] for r in rows}:
            self.assertEqual({r["color"] for r in rows if r["place"] == n}, set(maker.COLORS))
        recorded = np.array([r["balls_cm"][r["color"]] for r in PLAN["episodes"]])
        for r in rows:
            p = np.array(r["balls_cm"][r["color"]])
            self.assertGreaterEqual(np.linalg.norm(recorded - p, axis=1).min(), maker.TEST_CM - 1e-9)
            self.assertTrue(maker.apart(np.array(list(r["balls_cm"].values()))), r)
            for q in r["balls_cm"].values():
                self.assertFalse(maker.within(q, *maker.REST_TEST), r)


class Rules(unittest.TestCase):
    def test_results(self):
        self.assertIn("有用，可以换", rules.decide(pairs((0, 27, 7, 1)))["result"])
        self.assertIn("没有证明有用", rules.decide(pairs((0, 27, 4, 1)))["result"])
        self.assertIn("对得更准", rules.decide(pairs((0, 27, 4, 1), cm=(0.6, 0.2)))["result"])
        self.assertIn("别处变差", rules.decide(pairs((0, 27, 9, 0), (0, 9, 0, 3)))["result"])
        self.assertAlmostEqual(rules.one_sided(5, 0), 1 / 32)

    def test_no_result_before_the_end(self):
        with self.assertRaises(ValueError):
            rules.decide(pairs()[:-1])


if __name__ == "__main__":
    unittest.main()
