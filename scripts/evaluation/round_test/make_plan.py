"""选 10 个新摆法，定好顺序，写进 plan.json（后面几次是 plan_2.json、plan_3.json）。每次测试开始之前运行一次。只读录像和旧计划，不开摄像头。

用法：make_plan.py 3（4 是大模型测试 order_test 的摆法）

- 每一轮近、中、远（离底座转轴 25.5–29.5、30.5–34.5、35.5–39 cm）各一个球。
  六种颜色搭配先各用一次，再加四种，所以每种颜色在每个区域是 3 或 4 次。
- 不用以前的摆法：和录制过的、以前测试用过的、在 Agent 里试过的摆法比，三个球平均至少差 2 cm，第 2、3 次测试 1.7 cm，大模型测试 1.5 cm（颜色随便配）。
- 每个球离以前测试和调试用过的每个球的位置至少 0.7 cm，第 2、3 次 0.4 cm。
- 从第 3 次起，球不放在夹爪停放的地方（REST）：手臂每次回家都要停在那里，会碰到还没收的球。
- 球和球至少隔 6 cm，都在录制过的范围里。所以这个测试不包括贴在一起的球和范围外的球。
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE, THREE_BALLS = Path(__file__).resolve().parent, Path.home() / "three_balls"
RUNS = HERE.parents[2] / "outputs/agent_runs"
sys.path[:0] = [str(THREE_BALLS / "formal"), str(THREE_BALLS / "mark")]
import make_plan as old  # noqa: E402
from ball_finder import analyse  # noqa: E402
from pose import find_camera, to_table  # noqa: E402

ROUNDS = 10
TEST = sys.argv[1] if len(sys.argv) > 1 else "1"
FILES = {"1": "plan.json", "2": "plan_2.json", "3": "plan_3.json", "4": "../order_test/layouts.json"}
SEED = 20261226 + int(TEST)
# 能用的地方不大，第 1 次测试以后空位更少，所以第 2 次的要求放低一点。cm
LAYOUT_CM, BALL_CM = {"1": (2.0, 0.7), "2": (1.7, 0.4), "3": (1.7, 0.4), "4": (1.5, 0.4)}[TEST]
# x 从、到，y 从、到，cm。球心在这个范围外，夹爪回家和停放时离球大约 0.7 cm 以上（按 SO-101 的外形算）
REST = (0.0, 31.25, -2.0, 6.25) if TEST >= "3" else None
COLORS = old.COLORS


def in_rest(p) -> bool:
    return REST is not None and REST[0] < p[0] < REST[1] and REST[2] < p[1] < REST[3]


def planned(file: Path) -> list:
    plan = json.loads(file.read_text())
    layouts = plan["layouts"].values() if "layouts" in plan else plan["episodes"]
    return [[v["balls_cm"][c] for c in COLORS] for v in layouts]


def filmed(folders: list[Path]) -> list:
    """手摆的调试：从录像的第一批画面里量出球的位置。看不全三个球的只留看到的。"""
    result = []
    for folder in folders:
        video, frames = cv2.VideoCapture(str(folder / "video.mp4")), []
        while len(frames) < 5 and (got := video.read())[0]:
            frames.append(got[1][:, :640])
        if not frames:
            continue
        frame = np.mean(frames, 0).round().astype(np.uint8)
        camera, seen = find_camera(frame), analyse(frame).centers
        if camera is None:
            print("看不清，跳过：", folder)
            continue
        places = {c: to_table(camera, [seen[c]])[0] for c in COLORS if c in seen}
        result.append([places.get(c, np.full(2, np.nan)) for c in COLORS])
    return result


def distance(layout: np.ndarray, others: np.ndarray) -> float:
    return float(np.linalg.norm(others[:, old.ORDERS] - layout, axis=-1).mean(-1).min())


def main() -> None:
    target = HERE / FILES[TEST]
    if target.exists():
        raise SystemExit(f"{target.name} 已经有了，没有改它。")
    tests = planned(THREE_BALLS / "formal/plan.json") + planned(THREE_BALLS / "compare/plan.json")
    for name, file in FILES.items():
        if name < TEST:
            tests += planned(HERE / file)
    if TEST >= "4":  # 新模型的试抓
        tests += [[v["balls_cm"][c] for c in COLORS] for v in json.loads((HERE.parent / "near_trial/plan.json").read_text())["layouts"]]
    folders = sorted(RUNS.glob("2*")) + sorted((RUNS.parent / "round_test_2").glob("*/runs/2*")) + [f for n in ("tries", "tries_checked", "tries_retry") for f in sorted((THREE_BALLS / n).glob("2*_*"))]
    hand = np.array(filmed([f for f in folders if (f / "video.mp4").exists()]), float).reshape(-1, 3, 2)
    whole = hand[~np.isnan(hand).any((1, 2))]
    extra = planned(THREE_BALLS / "extra/plan_extra.json")
    known = np.concatenate([old.recorded, np.array(extra), np.array(tests), whole])
    spots = np.concatenate([np.array(tests).reshape(-1, 2), hand.reshape(-1, 2)])
    spots = spots[~np.isnan(spots).any(1)]
    print(f"known layouts {len(known)} (hand placed {len(whole)}), test spots {len(spots)}")

    rng = np.random.default_rng(SEED)
    grid = np.array([[x, y] for x in np.arange(24, 45, 0.25) for y in np.arange(-6, 20, 0.25)])
    grid = np.array([p for p in grid if old.allowed(p) and not in_rest(p) and np.linalg.norm(spots - p, axis=1).min() >= BALL_CM])
    far = np.linalg.norm(grid - old.AXIS, axis=1)
    zone = [grid[(far >= a) & (far <= b)] for a, b in old.REGIONS.values()]
    print("possible places near / middle / far:", *map(len, zone))
    pool, tried = [], 0
    while len(pool) < 1000:
        tried += 1
        if tried > 4000000:
            raise SystemExit(f"只找到 {len(pool)} 个")
        layout = np.array([z[rng.integers(len(z))] for z in zone])
        if old.apart(layout) and distance(layout, known) >= LAYOUT_CM:
            pool.append(layout)
    pool = np.array(pool)

    def spread(pick: list) -> tuple[float, float]:
        s = pool[pick]
        gaps = np.linalg.norm(s[:, None] - s[None], axis=-1) + 99 * np.eye(len(pick))[..., None]
        return float(gaps.min()), float(gaps.min(0).mean())

    pick = list(rng.choice(len(pool), ROUNDS + 1, replace=False))
    best = spread(pick)
    for _ in range(40000):
        trial = pick.copy()
        trial[rng.integers(len(pick))] = int(rng.integers(len(pool)))
        if len(set(trial)) == len(pick) and (value := spread(trial)) >= best:
            pick, best = trial, value
    chosen = pool[rng.permutation(pick)]

    # 每行：近、中、远各是哪种颜色。三个轮换让每种颜色在每个区域多一次，最后一个随机
    turn = rng.permutation(3)
    orders = [*old.ORDERS, turn, np.roll(turn, 1), np.roll(turn, 2), old.ORDERS[rng.integers(6)]]
    orders = [orders[i] for i in rng.permutation(ROUNDS)] + [np.arange(3)]
    layouts = {}
    for name, places, order in zip([*map(str, range(1, ROUNDS + 1)), "练习"], chosen, orders, strict=True):
        layout = np.empty((3, 2))
        for region, color in enumerate(order):
            layout[color] = places[region]
        layouts[name] = {
            "balls_cm": {c: layout[i].round(2).tolist() for i, c in enumerate(COLORS)},
            "region": {COLORS[c]: list(old.REGIONS)[r] for r, c in enumerate(order)},
            "nearest_known_layout_cm": round(distance(layout, known), 1),
            "nearest_test_ball_cm": round(float(np.linalg.norm(spots[:, None] - layout, axis=-1).min()), 1),
        }
    plan = {"seed": SEED, "model": "act_marked_v2", "checkpoint": 100000, "layouts": layouts}
    target.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")
    print(f"written: {target}; nearest two of one region {best[0]:.1f} cm")


if __name__ == "__main__":
    main()
