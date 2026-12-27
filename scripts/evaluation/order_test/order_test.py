"""大模型版本的真机测试：10 条指令，每条一次，每条一种新摆法。用 scripts/run_order_test.sh 启动。

每一条：摆球画面 -> run_agent.sh --order（平时的程序）-> 人确认 -> 记一行 results.csv。
怎么算成功在 order_rules.py。摆球画面、冻结和记录的写法用 round_test.py 里的。
"""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent / "round_test"), str(ROOT / "src")]
import order_rules as rules  # noqa: E402
import round_test as rt  # noqa: E402

from agent.claude_cli import find_program  # noqa: E402

FOLDER = Path(os.environ.get("ORDER_FOLDER", ROOT / "outputs/order_test"))
NAMES, PRACTICE = rt.NAMES, rt.PRACTICE
PLACES = {"in_box": "盒子里", "on_mat": "垫子上", "elsewhere": "别处"}
CAUSES = {
    "1": ("人、猫或别的东西不小心碰到了，或者停电", "外来的意外"),
    "2": ("摄像头自己断开", "摄像头断开"),
    "3": ("大模型听错了、目标或顺序不对、该问没问", "大模型"),
    "4": ("抓球的问题：夹不住、卡住、碰走了球、停下来叫人", "抓球"),
    "5": ("程序出错或别的", "程序"),
}
QUOTA = re.compile(r"hit your .{0,30}limit|(usage|session|weekly|rate) limit|limit reached|out of (extra )?usage", re.I)  # claude -p 说额度用完时的话
FIELDS = [
    "轮", "编号", "提交", "claude版本", "指令", "pink", "blue", "green", "目标", "先后", "次数", "做完", "手臂动过", "叫人", "人停下", "大模型说",
    "碰过", "原因类别", "原因", "推动cm", "回答次数", "思考秒", "token", "合拢检查挪手", "秒", "松力", "摆放误差cm", "桌垫亮度", "红蓝比", "备注",
]  # fmt: skip


def prints() -> dict[str, str]:
    """冻结以后不能变的文件：以前那些，加上这次测试自己的。"""
    mine = [*sorted(HERE.glob("*.py")), HERE / "orders.json", HERE / "layouts.json", HERE.parent / "planner_test/my_judge.py", ROOT / "scripts/run_order_test.sh"]
    return old_prints() | {str(p.relative_to(Path.home())): rt.hashlib.sha256(p.read_bytes()).hexdigest() for p in mine}


# round_test.py 里的冻结和写表照用，只换成这次的文件和列
old_prints, rt.prints, rt.FIELDS = rt.prints, prints, FIELDS
rt.FREEZE = Path(os.environ.get("ORDER_FREEZE", HERE / "freeze.json"))


def load() -> dict:
    orders = json.loads((HERE / "orders.json").read_text())["orders"]
    plan = json.loads((HERE / "layouts.json").read_text())
    for name, case in orders.items():
        balls = plan["layouts"][name]["balls_cm"]
        case["balls_cm"] = {c: p for c, p in balls.items() if c not in case.get("start", [])}
    return plan | {"orders": orders}


def facts(run: Path) -> dict | None:
    """从日志里读发生了什么。手臂没有上力、大模型也没有被问过，就返回 None。"""
    lines = []
    for text in (run / "log.jsonl").read_text().splitlines():
        try:
            lines.append(json.loads(text))
        except json.JSONDecodeError:
            pass  # 突然断电时，最后一行可能只写了一半
    answers = [(i, x) for i, x in enumerate(lines) if "llm" in x]
    end = next((x for x in lines if "places" in x), None)
    if not answers and end is None:
        return None
    tools = [x for x in lines if "tool" in x]
    places, boxed, first = {}, [], None
    for x in tools:
        scene = x.get("scene") or {}
        if first is None and scene:
            first = scene
        boxed += [c for c, p in scene.items() if p == "in_box" and first.get(c) != "in_box" and c not in boxed]
        places |= scene
    talk = next((x for x in lines if "goal" in x), {})
    goal = talk.get("goal")
    if goal is None:  # 中途断掉：从它说过的话里找
        goal = next((a["collect"] for _, x in answers for n, a in x["calls"] if n == "set_goal" and "collect" in a), [])
    # 第一次回答之前在加载，不能算；以后每次都从上一条记录算起
    think = [x["time"] - lines[i - 1]["time"] for i, x in answers[1:]]
    end = end or {}
    return {
        "places": places | {c: p for c, p in end.get("places", {}).items() if p != "unknown"}, "boxed": boxed, "goal": goal,
        "tries": end.get("tries", {}), "done": end.get("done", False), "help": end.get("help", "中途断掉"), "stopped": end.get("stopped", False),
        "said": talk.get("said") or (answers[-1][1]["llm"] if answers else ""), "answers": len(answers), "think": think,
        "tokens": sum(sum(x.get("tokens") or [0]) for _, x in answers),
        "moved": any(x["tool"] in ("go_home", "pick_and_place") and x["status"] != "rejected" for x in tools),
        "moves": sum(x.get("check") in ("step", "UP") for x in lines), "seconds": lines[-1]["time"] - lines[answers[0][0] if answers else 0]["time"],
        "release": next((x["release"] for x in lines if "release" in x), ""),
    }  # fmt: skip


def pushed(run: Path, camera: np.ndarray, places: dict, start) -> dict[str, float]:
    """留在垫子上的球，开始和结束的位置差多少 cm。从录像的头尾各 5 张画面里量。看不清的不写。"""
    from ball_finder import analyse
    from pose import to_table

    video, frames = cv2.VideoCapture(str(run / "video.mp4")), []
    while (got := video.read())[0]:
        frames.append(got[1][:, :640])
        if len(frames) > 10:
            del frames[5]  # 只留头 5 张和最后 5 张
    if len(frames) < 10:
        return {}
    seen = [analyse(np.mean(part, 0).round().astype(np.uint8)).centers for part in (frames[:5], frames[-5:])]
    result = {}
    for c in NAMES:
        if places.get(c) == "on_mat" and c not in start and all(c in s for s in seen):
            a, b = to_table(camera, [seen[0][c], seen[1][c]])
            result[c] = round(float(np.linalg.norm(a - b)), 2)
    return result


def confirm(name: str, run: Path, seen: dict, now: dict, case: dict, camera) -> dict:
    """人确认结果。只问发生了什么，不问算不算成功。"""
    print(f"\n—— 第 {name} 条“{case['order']}”，{run.name} ——")
    quota = bool(QUOTA.search(seen["help"]))
    places = {c: seen["places"].get(c) or ("in_box" if c in case.get("start", []) else "on_mat") for c in NAMES}
    text = "，".join(f"{NAMES[c]}在{PLACES.get(p, '看不清的地方')}" for c, p in places.items())
    if rt.ask(f"现在：{text}。和你看到的一样吗？(y/n)", ("y", "n")) == "n" or not set(places.values()) <= set(PLACES):
        for c in NAMES:
            places[c] = {"1": "in_box", "2": "on_mat", "3": "elsewhere"}[rt.ask(f"{NAMES[c]}在哪里？ 1 盒子里  2 垫子上  3 别处", ("1", "2", "3"))]
    print("有没有人或猫碰过球、盒子、桌垫或手臂？  1 没有   2 不小心碰到   3 故意帮忙")
    touched = rt.TOUCHED[rt.ask("输入数字：", rt.TOUCHED)]
    try:
        far = pushed(run, camera, places, case.get("start", []))
    except Exception as e:  # noqa: BLE001 量不出来不能影响成绩
        print(f"没有量出球有没有被推动：{e}")
        far = {}
    light = now.get("light", {})
    row = {
        "轮": name, "编号": run.name, "提交": now["commit"], "claude版本": now.get("claude", ""), "指令": case["order"], **places,
        "目标": " ".join(seen["goal"]), "先后": " ".join(seen["boxed"]), "次数": " ".join(f"{c}:{n}" for c, n in seen["tries"].items() if n),
        "做完": "是" if seen["done"] else "否", "手臂动过": "是" if seen["moved"] else "否", "叫人": seen["help"],
        "人停下": "是" if seen["stopped"] else "否", "大模型说": seen["said"], "碰过": touched, "原因类别": "", "原因": "",
        "推动cm": " ".join(f"{c}:{d}" for c, d in far.items()), "回答次数": seen["answers"], "思考秒": " ".join(f"{t:.1f}" for t in seen["think"]),
        "token": seen["tokens"], "合拢检查挪手": seen["moves"], "秒": round(seen["seconds"], 1), "松力": seen["release"] or "日志里没有",
        "摆放误差cm": max(now["placed_cm"].values()), "桌垫亮度": light.get("mat"), "红蓝比": light.get("warm"), "备注": "",
    }  # fmt: skip
    if quota:
        row |= {"原因类别": "额度用完", "原因": "Claude 额度用完", "备注": seen["help"]}
    elif touched == rt.TOUCHED["2"]:
        row |= {"原因类别": "外来的意外", "原因": CAUSES["1"][0]}
    elif rules.verdict(row, case) != rules.WIN:
        print("这一条没有做成，是什么原因？\n" + "\n".join(f"  {k} {v[0]}" for k, v in CAUSES.items()))
        cause, kind = CAUSES[rt.ask("输入数字：", CAUSES)]
        row |= {"原因类别": kind, "原因": cause}
    if row["原因类别"] and not quota:
        while not (note := input("用一句话写下发生了什么： ").strip()):
            pass
        row["备注"] = note
    return row


def judge_open(folder: Path, plan: dict, setup: dict) -> list[dict]:
    """还没有记结果的那一条。上次中途停下的也在这里补上。"""
    current = folder / "current.json"
    if not current.exists():
        return []
    now, known, rows = json.loads(current.read_text()), {r["编号"] for r in rt.read(folder)}, []
    for run in sorted((folder / "runs").glob("2*")):
        if run.name < now["since"] or run.name in known or not (run / "log.jsonl").exists():
            continue
        if seen := facts(run):
            case = plan["orders"][now["round"]]
            row = confirm(now["round"], run, seen, now, case, np.array(setup["camera"]))
            rt.add(folder, row)
            rows.append(row)
            print(f"记下了：{rules.verdict(row, case)}。")
    return rows


def finished(folder: Path, plan: dict) -> set[str]:
    return {r["轮"] for r in rt.read(folder) if rules.verdict(r, plan["orders"][r["轮"]]) != rules.REDO}


def summary(plan: dict, folder: Path) -> str:
    orders = {n: c for n, c in plan["orders"].items() if n != PRACTICE}
    judged = [(r, rules.verdict(r, orders[r["轮"]])) for r in rt.read(folder)]
    redone, rows = [r for r, v in judged if v == rules.REDO], [(r, v) for r, v in judged if v != rules.REDO]
    lines = [f"做完 {len(rows)}/{len(orders)} 条。重做 {len(redone)} 次。"]
    lines += [f"  第 {r['轮']} 条重做：{r['原因']}；{r['备注']}" for r in redone]
    if len(rows) < len(orders):
        return "\n".join([*lines, "全部做完以后再算成功率。"])
    act = [(r, v) for r, v in rows if orders[r["轮"]].get("wanted") != []]
    ask = [(r, v) for r, v in rows if orders[r["轮"]].get("wanted") == []]
    won = [r for r, v in rows if v == rules.WIN]
    lines += [
        f"\n整条成功：{rt.wilson(len(won), len(rows))}",
        f"  要动手的：{sum(v == rules.WIN for _, v in act)}/{len(act)}；应该先问或者说做不到的：{sum(v == rules.WIN for _, v in ask)}/{len(ask)}",
    ]
    far = [(r["轮"], *x.split(":")) for r, _ in rows for x in r["推动cm"].split()]
    moved = [f"第 {n} 条{NAMES[c]} {d} cm" for n, c, d in far if float(d) >= rules.PUSHED_CM]
    lines.append(f"留在垫子上的球：量到 {len(far)} 个，其中 {len(moved)} 个被推了 {rules.PUSHED_CM} cm 以上" + ("：" + "，".join(moved) if moved else ""))
    if think := [float(t) for r, _ in rows for t in r["思考秒"].split()]:
        lines.append(f"大模型每次思考：中位数 {np.median(think):.1f} 秒，最长 {max(think):.1f} 秒；一共 {sum(int(r['token']) for r, _ in rows)} 个 token")
    if times := [float(r["秒"]) for r, v in act if v == rules.WIN]:
        lines.append(f"成功的一条用时：中位数 {np.median(times):.0f} 秒，包括等人确认目标")
    lines += [f"  第 {r['轮']} 条失败“{r['指令']}”：{r['原因']}；{r['备注']}" for r, v in rows if v == rules.LOSS]
    lines.append("注意：只有 10 条，所以区间很宽。目标由人确认过才动手，所以这不是完全没有人看着的成绩。")
    return "\n".join(lines)


def run_order(plan: dict, folder: Path, setup: dict, name: str, title: str, view) -> None:
    case = plan["orders"][name]
    inside = "、".join(NAMES[c] for c in case.get("start", []))
    first = f"盒子里只放{inside}" if inside else "把盒子清空"
    print(f"\n===== {title} =====\n指令：{case['order']}\n{first}，手臂放在起始姿势。在窗口里把{'、'.join(NAMES[c] for c in case['balls_cm'])}放进各自的圈，都变绿以后手移开，按 Enter。")
    answer = view(f"{title}（{first}）", np.array(setup["camera"]), np.array(setup["things"]), case["balls_cm"])
    if answer is None:
        raise SystemExit("窗口关了。再运行一次，会从这一条继续。")
    frame, check = answer
    since = time.strftime("%Y%m%d_%H%M%S")
    cv2.imencode(".png", frame)[1].tofile(folder / f"placed_{name}_{since}.png")
    version = subprocess.run([find_program(), "--version"], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=30).stdout.strip()
    rt.save(folder / "current.json", {"round": name, "since": since, "commit": rt.git("rev-parse", "--short", "HEAD"), "claude": version,
                                      "placed_cm": check.away_cm, "light": rt.light_of(frame)})  # fmt: skip
    print("目标不对，就在确认目标时按 Ctrl+C，这一条算失败。目标对，就按 Enter。")
    command = ["bash", str(ROOT / "scripts/run_agent.sh"), "--order", case["order"], "--model", plan["model"], "--checkpoint", str(plan["checkpoint"]),
               "--output", str(folder / "runs")]  # fmt: skip
    before = signal.signal(signal.SIGINT, lambda *_: None)  # Ctrl+C 只交给 run_agent，它会停住手臂
    try:
        subprocess.run(command, check=False)
    finally:
        signal.signal(signal.SIGINT, before)


def main(view=rt.window) -> None:
    plan, what = load(), sys.argv[1:]
    if what == ["冻结"]:
        return rt.freeze()
    if what == ["统计"]:
        return print(summary(plan, FOLDER))
    if what not in ([], [PRACTICE]):
        raise SystemExit("用法：run_order_test.sh，后面可以加 练习、统计 或 冻结。")
    practice = bool(what)
    folder = FOLDER / "practice" if practice else FOLDER
    if not practice:
        rt.still_frozen()
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    setup = rt.prepare(folder, view)
    judge_open(folder, plan, setup)
    names = [PRACTICE] if practice else [n for n in plan["orders"] if n != PRACTICE]
    while name := next((n for n in names if practice or n not in finished(folder, plan)), None):
        if not practice:
            rt.still_frozen()
        again = any(r["轮"] == name for r in rt.read(folder))
        title = "练习一条，不算成绩" if practice else f"第 {name}/{len(names)} 条{'（重做）' if again else ''}"
        run_order(plan, folder, setup, name, title, view)
        rows = judge_open(folder, plan, setup)
        if not rows:
            print("大模型还没有被问过，所以不算一条。")
        if practice:
            return None
        if any(r["原因类别"] == "额度用完" for r in rows):
            print("Claude 的额度用完了，先停在这里。等额度恢复以后再运行一次，会从这一条重做。")
            break
        if len(finished(folder, plan)) < len(names) and rt.ask("Enter 做下一条，q 先停下（以后可以接着做）", ("", "q")) == "q":
            break
    print("\n" + summary(plan, folder))
    return None


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n停下了。再运行一次会接着做。")
