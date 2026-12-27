"""试抓新模型的计划：范围对、球分得开、不碰正式对比的摆法。"""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

if not (Path.home() / "three_balls/mark").exists():
    raise unittest.SkipTest("要用仓库外面的录制和标球程序")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/recording/near"))
from make_near_plan import COLORS, REST_TEST, TEST_CM, allowed, apart, too_like, within  # noqa: E402


class TrialPlan(unittest.TestCase):
    def test_plan(self):
        plan = json.loads((ROOT / "scripts/evaluation/near_trial/plan.json").read_text())
        near = ROOT / "scripts/recording/near"
        tests = json.loads((near / "plan_compare.json").read_text())
        areas = {a["name"]: a for a in json.loads((near / "areas.json").read_text())["areas"]}
        self.assertEqual((plan["model"], plan["checkpoint"]), ("act_marked_near", 100000))
        tries = [(l["balls_cm"], t) for l in plan["layouts"] for t in l["tries"]]
        self.assertEqual(Counter((t["where"], t["color"]) for _, t in tries), Counter((w, c) for w in [*areas, "别处"] for c in COLORS))
        targets = np.array([p["balls_cm"][p["color"]] for p in tests["pairs"]])
        for balls, t in tries:
            p = np.array(balls[t["color"]])
            self.assertTrue(allowed(p) and not within(p, *REST_TEST))
            self.assertGreaterEqual(np.linalg.norm(targets - p, axis=1).min(), TEST_CM)
            inside = [n for n, a in areas.items() if within(p, a["x"], a["y"])]
            self.assertEqual(inside or ["别处"], [t["where"]])
        for l in plan["layouts"]:
            self.assertTrue(apart(np.array([l["balls_cm"][c] for c in COLORS])))
            self.assertFalse(too_like(l["balls_cm"], tests))


if __name__ == "__main__":
    unittest.main()
