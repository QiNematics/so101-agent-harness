"""选补录的摆法 plan_near.json，和以后新旧模型对比的摆法 plan_compare.json。只读，不开摄像头，不碰手臂。

用法：make_near_plan.py          第一次
      make_near_plan.py --again  改了 areas.json 以后重做；已经开始录就拒绝

补录：
- 球放在 areas.json 的范围里，每个范围录几段也写在那里。三种颜色一样多，都从起始姿势开始。
- 夹爪停放的地方（gripper_rests）不放球：手臂一开始就会压到它。
- 一个摆法里尽量有两个要录的球（不同范围、不同颜色），录两段，少摆几次。
- 留出的段是整个摆法一起留出，不参加训练，也不在前 5 段里。
对比：
- 先选对比的位置，补录再避开它们，至少 TEST_CM。所以对比用的是没有专门录过的位置。
- 补录范围里 12 个位置、别处 4 个位置，每个位置三种颜色各一次。同一个摆法，新旧模型紧接着各试一次，谁先谁后随机。
"""

import json
import os
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

HERE, THREE_BALLS = Path(__file__).resolve().parent, Path.home() / "three_balls"
sys.path.insert(0, str(THREE_BALLS / "formal"))
from make_plan import COLORS, allowed, apart  # noqa: E402

SEED, TEST_CM, INSIDE, OUTSIDE = 20261227, 0.7, 12, 4
LAYOUT_CM = 2.0  # 三个球平均离对比的摆法至少这么远，颜色随便配。录制时要求 1.0，球又可以摆偏 1.0，所以是 2.0
REST_TEST = ((0.0, 31.25), (-2.0, 6.25))  # 对比时球不放在这里，和第 3 次成功率测试一样
DATA = Path(os.environ.get("NEAR_DATA", THREE_BALLS / "data")) / "so101_three_balls_near"


def within(p, x, y) -> bool:
    return x[0] <= p[0] < x[1] and y[0] <= p[1] < y[1]


def spread(pool: np.ndarray, count: int, rng, used=(), tries: int = 300) -> list:
    """一个一个地选，每次在随机的候选里挑离已经选过的最远的。"""
    chosen, used = [], [np.asarray(u) for u in used]
    for _ in range(count):
        some = pool[rng.integers(len(pool), size=tries)]
        gap = np.min([np.linalg.norm(some - u, axis=1) for u in used], axis=0) if used else np.zeros(tries)
        chosen.append(some[int(gap.argmax())])
        used.append(chosen[-1])
    return chosen


def fill(balls: dict, pool: np.ndarray, rng) -> dict | None:
    """没有定位置的球放到别处，三个球要分得开。"""
    for _ in range(3000):
        full = {c: balls[c] if c in balls else pool[rng.integers(len(pool))] for c in COLORS}
        if apart(np.array([full[c] for c in COLORS])):
            return full
    return None


def cm(balls: dict) -> dict:
    return {c: np.round(balls[c], 2).tolist() for c in COLORS}


def too_like(balls: dict, tests: dict) -> bool:
    """和对比的某个摆法太像。"""
    mine = np.array([balls[c] for c in COLORS])
    theirs = np.array([[p["balls_cm"][c] for c in COLORS] for p in tests["pairs"]])
    return min(np.linalg.norm(theirs[:, list(o)] - mine, axis=-1).mean(-1).min() for o in permutations(range(3))) < LAYOUT_CM


def separate(plan: dict, tests: dict, others: np.ndarray) -> None:
    """太像的摆法：要录的球不动，只把陪着的球挪开。别的摆法不变。"""
    rng = np.random.default_rng(SEED + 1)
    for number in sorted({e["layout"] for e in plan["episodes"]}):
        same = [e for e in plan["episodes"] if e["layout"] == number]
        if not too_like(same[0]["balls_cm"], tests):
            continue
        keep = {e["color"]: np.array(e["balls_cm"][e["color"]]) for e in same}
        for _ in range(500):
            balls = fill(keep, others, rng)
            if balls and not too_like(balls, tests):
                break
        else:
            raise SystemExit(f"摆法 {number} 和对比的太像，挪不开。")
        for e in same:
            e["balls_cm"] = cm(balls)
        print(f"摆法 {number} 和对比的太像，已经挪开陪着的球")


def compare_plan(inside: np.ndarray, outside: np.ndarray, rng) -> dict:
    places = [("补录范围里", p) for p in spread(inside, INSIDE, rng)] + [("别处", p) for p in spread(outside, OUTSIDE, rng)]
    others, pairs = np.concatenate([inside, outside]), []
    for number, (where, p) in enumerate(places, 1):
        for color in COLORS:
            balls = fill({color: p}, others, rng)
            assert balls, (where, p)
            pairs.append({"place": number, "where": where, "color": color, "balls_cm": cm(balls)})
    # 谁先：每个范围里一半旧的先，一半新的先
    for where in ("补录范围里", "别处"):
        mine = [p for p in pairs if p["where"] == where]
        for p, first in zip(mine, rng.permutation([i % 2 for i in range(len(mine))]), strict=True):
            p["order"] = ["old", "new"] if first else ["new", "old"]
    return {"seed": SEED, "pairs": [pairs[i] | {"pair": n} for n, i in enumerate(rng.permutation(len(pairs)), 1)]}


def wanted(areas: list, rng) -> list:
    """每一段：（范围，颜色，留出）。每个范围里和留出里，颜色都尽量一样多。"""
    result = []
    for n, a in enumerate(areas):
        for count, holdout in ((a["episodes"] - a["holdout"], False), (a["holdout"], True)):
            turn = rng.permutation(3)
            result += [(n, COLORS[turn[i % 3]], holdout) for i in range(count)]
    return [result[i] for i in rng.permutation(len(result))]


def near_plan(areas: list, pools: list, others: np.ndarray, rng) -> dict:
    todo, used, layouts = wanted(areas, rng), [], []
    while todo:
        n, color, holdout = todo.pop(0)
        partner = next((t for t in todo if t[0] != n and t[1] != color and t[2] == holdout), None)
        for attempt in range(400):
            two = partner is not None and attempt < 300  # 两个放不开，就只录一个
            balls = {color: spread(pools[n], 1, rng, used, 20)[0]}
            if two:
                balls[partner[1]] = spread(pools[partner[0]], 1, rng, [*used, balls[color]], 20)[0]
                if np.linalg.norm(balls[color] - balls[partner[1]]) < 6:
                    continue
            if full := fill(balls, others, rng):
                break
        else:
            raise SystemExit("找不到分得开的摆法。请把 areas.json 里的范围放大，或者减少段数。")
        used += list(balls.values())
        slots = [(n, color)] + ([partner[:2]] if two else [])
        if two:
            todo.remove(partner)
        layouts.append((holdout, slots, full))
    layouts = [layouts[i] for i in rng.permutation(len(layouts))]
    layouts.sort(key=lambda x: x[0])  # 留出的放最后
    episodes = [
        {"layout": n, "balls_cm": cm(balls), "color": color, "start": "rest", "miss_cm": None, "holdout": holdout, "area": areas[a]["name"]}
        for n, (holdout, slots, balls) in enumerate(layouts, 1)
        for a, color in slots
    ]
    return {"seed": SEED, "check_after": 5, "areas": areas, "episodes": episodes}


def main() -> None:
    near, compare = HERE / "plan_near.json", HERE / "plan_compare.json"
    if near.exists() and "--again" not in sys.argv:
        raise SystemExit("计划已经有了。改了范围要重做，就加 --again。")
    if DATA.exists() or Path(f"{DATA}_marks").exists():
        raise SystemExit(f"已经开始录了（{DATA}），计划不能再改。")
    rng, setting = np.random.default_rng(SEED), json.loads((HERE / "areas.json").read_text())
    areas, rest = setting["areas"], setting["gripper_rests"]
    grid = np.array([[x, y] for x in np.arange(24, 45, 0.25) for y in np.arange(-9, 20, 0.25)])
    grid = np.array([p for p in grid if allowed(p)])
    mine = np.array([any(within(p, a["x"], a["y"]) for a in areas) for p in grid])
    test_ok = np.array([not within(p, *REST_TEST) for p in grid])
    tests = compare_plan(grid[mine & test_ok], grid[~mine & test_ok], rng)
    at = np.array([p["balls_cm"][p["color"]] for p in tests["pairs"]])
    free = np.array([not within(p, rest["x"], rest["y"]) for p in grid])
    clear = np.array([np.linalg.norm(at - p, axis=1).min() >= TEST_CM for p in grid])
    pools = [grid[free & clear & np.array([within(p, a["x"], a["y"]) for p in grid])] for a in areas]
    for a, pool in zip(areas, pools, strict=True):
        print(f"{a['name']}：可以放的地方 {len(pool) / 16:.0f} 平方厘米，录 {a['episodes']} 段")
        if len(pool) < 16:
            raise SystemExit("这个范围里能放球的地方太小。")
    plan = near_plan(areas, pools, grid[free], rng)
    separate(plan, tests, grid[free])
    near.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")
    compare.write_text(json.dumps(tests, indent=1, ensure_ascii=False) + "\n")
    print(f"写好了：补录 {len(plan['episodes'])} 段，{plan['episodes'][-1]['layout']} 个摆法；对比 {len(tests['pairs'])} 对")


if __name__ == "__main__":
    main()
