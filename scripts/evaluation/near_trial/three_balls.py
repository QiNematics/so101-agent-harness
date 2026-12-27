"""用新模型或 v2 连续收三个球，按圈摆球，比较合拢前手偏了多少。用 scripts/run_three_balls.sh 启动。

固定规则、合拢前检查和重试都和平时一样；这里只是换模型、固定摆法，再把日志里的偏差算出来。
三种摆法来自大模型测试的计划：练习那一种没有用过，另外两种摆过，但球没有被抓过。
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / "round_test"), str(ROOT / "src")]
import round_test as rt  # noqa: E402

from robot.grasp_check.arm import ball_place  # noqa: E402
from robot.grasp_check.guard import LINK  # noqa: E402

FOLDER = Path(os.environ.get("THREE_FOLDER", ROOT / "outputs/three_balls"))
SETUP = Path(os.environ.get("THREE_SETUP", ROOT / "outputs/order_test/setup.json"))  # 大模型测试时记下的相机和盒子
LAYOUTS = {"1": "练习", "2": "3", "3": "6"}
MODELS = {"新": "act_marked_near", "v2": "act_marked_v2"}


def closings(run: Path) -> list[dict]:
    """每次模型准备合拢时，球离该在的位置多远；检查挪了几步；夹住没有。"""
    colors, result, now, results = iter(rt.NAMES), [], [], []
    for text in (run / "log.jsonl").read_text().splitlines():
        x = json.loads(text)
        if x.get("check") == "closing planned":
            cm = None
            if x["spot"]:
                joints, spot = np.array(x["joints"], float), np.array(x["spot"], float)
                cm = float(np.linalg.norm(ball_place(joints, spot) - ball_place(joints, np.array(LINK["target_px"], float))))
            now.append({"cm": cm, "inside": x["inside"], "steps": 0, "held": None})
        elif x.get("check") == "step" and now:
            now[-1]["steps"] += 1
        elif x.get("check") == "grasped?" and now:
            now[-1]["held"] = x["ball"]
        elif x.get("tool") == "pick_and_place" and x["status"] != "rejected":
            results.append((now, x["status"]))
            now = []
    color = next(colors)
    for part, status in results:  # 固定规则按粉、蓝、绿收；没收好就接着收同一个
        result += [c | {"color": color} for c in part]
        if status == "ok":
            color = next(colors, color)
    return result


def show(folder: Path) -> str:
    lines, total = [], {m: [] for m in MODELS}
    for run in sorted((folder / "runs").glob("*/2*")):
        layout, model = run.parent.name.split("_")
        lines.append(f"摆法 {layout}，{MODELS[model]}，{run.name}")
        for c in closings(run):
            far = "看不到球" if c["cm"] is None else f"偏 {c['cm']:.1f} cm"
            fix = "不用修正" if c["inside"] else f"挪了 {c['steps']} 步"
            held = {True: "夹住", False: "没夹住", None: "没有合拢"}[c["held"]]
            lines.append(f"  {rt.NAMES[c['color']]}：合拢前{far}，{fix}，{held}")
            total[model].append(c)
    for model, part in total.items():
        if seen := [c["cm"] for c in part if c["cm"] is not None]:
            lines.append(f"{MODELS[model]} 一共 {len(part)} 次合拢：偏差中位数 {np.median(seen):.1f} cm，最大 {max(seen):.1f} cm，不用修正的 {sum(c['inside'] for c in part)} 次")
    return "\n".join(lines) or "还没有做过。"


def main(view=rt.window) -> None:
    what = sys.argv[1:]
    if what == ["比较"]:
        return print(show(FOLDER))
    layout, model = (what + ["1", "新"][len(what) :])[:2] if len(what) <= 2 else ("", "")
    if layout not in LAYOUTS or model not in MODELS:
        raise SystemExit("用法：run_three_balls.sh 1 或 2 或 3，后面可以加 v2；或者 run_three_balls.sh 比较")
    balls = json.loads((HERE.parent / "order_test/layouts.json").read_text())["layouts"][LAYOUTS[layout]]["balls_cm"]
    output = FOLDER / "runs" / f"{layout}_{model}"
    output.mkdir(parents=True, exist_ok=True)
    setup = json.loads(SETUP.read_text()) if SETUP.exists() else rt.prepare(FOLDER, view)
    title = f"摆法 {layout}，{MODELS[model]}"
    print(f"\n===== {title}，不算成绩 =====\n把盒子清空，手臂放在起始姿势。在窗口里把三个球放进各自的圈，都变绿以后手移开，按 Enter。")
    answer = view(title, np.array(setup["camera"]), np.array(setup["things"]), balls)
    if answer is None:
        raise SystemExit("窗口关了，没有开始。")
    rt.light_of(answer[0])
    since = time.strftime("%Y%m%d_%H%M%S")
    before = signal.signal(signal.SIGINT, lambda *_: None)  # Ctrl+C 只交给 run_agent，它会停住手臂
    try:
        subprocess.run(["bash", str(ROOT / "scripts/run_agent.sh"), "--model", MODELS[model], "--checkpoint", "100000", "--output", str(output)], check=False)
    finally:
        signal.signal(signal.SIGINT, before)
    if any(r.name >= since for r in output.glob("2*")):
        print("\n" + show(FOLDER))
    return None


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n停下了。")
