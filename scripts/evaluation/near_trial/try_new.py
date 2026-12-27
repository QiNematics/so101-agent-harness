"""试抓新模型 act_marked_near：3 个摆法，每个抓三次，一共 9 次。用 scripts/run_new_model.sh 启动。

只看有没有明显问题，不算正式成绩，也不能用来说新模型比旧模型好。
每一次都是平时的 run_agent.sh，同样有合拢前检查，只换模型，--tries 1。
摆球画面、记录和读日志用的是成功率测试的函数（round_test.py，没有改动）。
"""

import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "round_test"))
from round_test import NAMES, ask, facts, prepare, save, window  # noqa: E402

FOLDER = Path(os.environ.get("TRIAL_FOLDER", ROOT / "outputs/new_model_trial"))
FIELDS = ["次", "编号", "模型", "步", "球", "范围", "进了盒子", "合拢前碰球", "合拢检查挪手", "叫人", "人停下", "秒", "备注"]
TOUCHED = {"1": "没有", "2": "碰到要抓的球", "3": "碰到别的球"}


def steps(plan: dict) -> list[dict]:
    """9 次：同一个摆法连着做，每次只要放回一个球。"""
    return [{"layout": n, "balls_cm": l["balls_cm"], **t} for n, l in enumerate(plan["layouts"], 1) for t in l["tries"]]


def read() -> list[dict]:
    file = FOLDER / "results.csv"
    if not file.exists():
        return []
    with open(file, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def add(row: dict) -> None:
    rows, temporary = [*read(), row], FOLDER / "results.tmp"
    with open(temporary, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, FOLDER / "results.csv")


def judge_open() -> bool:
    """手臂动过、还没有记结果的那一次。上次中途停下的也在这里补上。"""
    current = FOLDER / "current.json"
    if not current.exists():
        return False
    now, known, found = json.loads(current.read_text()), {r["编号"] for r in read()}, False
    for run in sorted((FOLDER / "runs").glob("2*")):
        if run.name < now["since"] or run.name in known or not (run / "log.jsonl").exists() or not (seen := facts(run)):
            continue
        name = NAMES[now["color"]]
        inside = seen["places"].get(now["color"]) == "in_box" or now["color"] in seen["confirmed"]
        print(f"\n—— 第 {now['try']} 次，{name}（{now['where']}）。程序认为它{'在' if inside else '不在'}盒子里。")
        box = ask("它真的在盒子里吗？(y/n)", ("y", "n"))
        print("合拢之前，手指碰到球了吗？  1 没有   2 碰到要抓的球   3 碰到别的球")
        touched = TOUCHED[ask("输入数字：", TOUCHED)]
        note = input("有别的情况就写一句，没有就按 Enter： ").strip()
        add({
            "次": now["try"], "编号": run.name, "模型": now["model"], "步": now["checkpoint"], "球": name, "范围": now["where"],
            "进了盒子": "是" if box == "y" else "否", "合拢前碰球": touched, "合拢检查挪手": seen["moves"], "叫人": seen["help"],
            "人停下": "是" if seen["stopped"] else "否", "秒": round(seen["seconds"], 1), "备注": note,
        })  # fmt: skip
        found = True
    return found


def summary(total: int) -> str:
    rows = read()
    lines = [f"试了 {len(rows)}/{total} 次。"]
    for title, part in (("右下角两个范围", [r for r in rows if r["范围"] != "别处"]), ("别处", [r for r in rows if r["范围"] == "别处"])):
        good, touched = sum(r["进了盒子"] == "是" for r in part), sum(r["合拢前碰球"] != "没有" for r in part)
        lines.append(f"{title}：进了盒子 {good}/{len(part)}，合拢前碰到球 {touched} 次")
    lines += [f"  第 {r['次']} 次，{r['球']}，{r['范围']}：没有进盒子。{r['叫人']} {r['备注']}" for r in rows if r["进了盒子"] == "否"]
    return "\n".join([*lines, "这不是正式成绩，只看有没有明显问题。"])


def grasp(plan: dict, setup: dict, number: int, total: int, step: dict, view) -> None:
    name = NAMES[step["color"]]
    title = f"第 {number}/{total} 次：抓{name}（{step['where']}）"
    print(f"\n===== {title} =====\n盒子清空，手臂放在起始姿势。三个球都放进各自的圈，变绿以后手移开，按 Enter。")
    answer = view(title, np.array(setup["camera"]), np.array(setup["things"]), step["balls_cm"])
    if answer is None:
        raise SystemExit("窗口关了。再运行一次，会从这一次继续。")
    since = time.strftime("%Y%m%d_%H%M%S")
    cv2.imencode(".png", answer[0])[1].tofile(FOLDER / f"placed_{number}_{since}.png")
    save(FOLDER / "current.json", {"try": number, "since": since, "color": step["color"], "where": step["where"], "balls_cm": step["balls_cm"],
                                   "placed_cm": answer[1].away_cm, "model": plan["model"], "checkpoint": plan["checkpoint"]})  # fmt: skip
    command = ["bash", str(ROOT / "scripts/run_agent.sh"), name[0], "--tries", "1", "--model", plan["model"],
               "--checkpoint", str(plan["checkpoint"]), "--output", str(FOLDER / "runs")]  # fmt: skip
    before = signal.signal(signal.SIGINT, lambda *_: None)  # Ctrl+C 只交给 run_agent，它会停住手臂
    try:
        subprocess.run(command, check=False)
    finally:
        signal.signal(signal.SIGINT, before)


def main(view=window) -> None:
    plan = json.loads((HERE / "plan.json").read_text())
    todo = steps(plan)
    if sys.argv[1:] == ["统计"]:
        return print(summary(len(todo)))
    if sys.argv[1:]:
        raise SystemExit("用法：run_new_model.sh，后面可以加 统计。")
    (FOLDER / "runs").mkdir(parents=True, exist_ok=True)
    judge_open()
    if len(read()) < len(todo):
        # 每次启动都重新看相机和盒子：两次之间可能碰过相机。旧的记录留着
        if (FOLDER / "setup.json").exists():
            os.replace(FOLDER / "setup.json", FOLDER / f"setup_{time.strftime('%Y%m%d_%H%M%S')}.json")
        setup = prepare(FOLDER, view)
    while (done := len(read())) < len(todo):
        grasp(plan, setup, done + 1, len(todo), todo[done], view)
        if not judge_open():
            print("手臂没有开始动，所以没有记录。")
        if len(read()) < len(todo) and ask("Enter 继续，q 先停下（以后可以接着做）", ("", "q")) == "q":
            break
    print("\n" + summary(len(todo)))
    return None


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n停下了。再运行一次会接着做。")
