"""选试抓新模型的 3 个摆法，写进 plan.json。只运行一次。只读别的文件，不开相机，不碰手臂。

每个摆法：右下角一个球，右下角左边一个球，别处一个球，各抓一次，一共 9 次。
避开正式对比的摆法（plan_compare.json），所以试抓不会影响以后的对比；也避开补录过的球的位置。
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEAR = HERE.parents[1] / "recording/near"
sys.path.insert(0, str(NEAR))
from make_near_plan import COLORS, REST_TEST, TEST_CM, allowed, apart, cm, too_like, within  # noqa: E402

SEED, LAYOUTS = 20261228, 3


def main() -> None:
    if (HERE / "plan.json").exists():
        raise SystemExit("计划已经有了。")
    rng = np.random.default_rng(SEED)
    areas = json.loads((NEAR / "areas.json").read_text())["areas"]
    tests = json.loads((NEAR / "plan_compare.json").read_text())
    recorded = json.loads((NEAR / "plan_near.json").read_text())["episodes"]
    used = np.array([p["balls_cm"][p["color"]] for p in [*tests["pairs"], *recorded]])
    grid = np.array([[x, y] for x in np.arange(24, 45, 0.25) for y in np.arange(-9, 20, 0.25)])
    grid = np.array([p for p in grid if allowed(p) and not within(p, *REST_TEST) and np.linalg.norm(used - p, axis=1).min() >= TEST_CM])
    where = [[within(p, a["x"], a["y"]) for p in grid] for a in areas]
    pools = [grid[np.array(w)] for w in where] + [grid[~np.any(where, axis=0)]]
    names = [a["name"] for a in areas] + ["别处"]
    print("可以放的格子：", dict(zip(names, map(len, pools), strict=True)))
    chosen: list[np.ndarray] = []
    layouts = []
    for n in range(LAYOUTS):
        best, best_gap = None, -1.0
        for _ in range(20000):
            balls = np.array([p[rng.integers(len(p))] for p in pools])
            gap = min((np.linalg.norm(balls - c, axis=1).min() for c in chosen), default=0.0)
            if gap <= best_gap or not apart(balls):
                continue
            colored = {COLORS[(k + n) % 3]: balls[k] for k in range(3)}  # 每种颜色在每个范围里各一次
            if not too_like(colored, tests):
                best, best_gap = (balls, colored), gap
        if best is None:
            raise SystemExit("找不到合适的摆法。")
        chosen.append(best[0])
        layouts.append({"balls_cm": cm(best[1]), "tries": [{"color": COLORS[(k + n) % 3], "where": names[k]} for k in range(3)]})
    plan = {"seed": SEED, "model": "act_marked_near", "checkpoint": 100000, "layouts": layouts}
    (HERE / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
