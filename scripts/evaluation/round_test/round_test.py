"""三球收纳的成功率测试：10 轮，每轮三个球，每轮一种新摆法。用 scripts/run_round_test.sh 启动。

每一轮：摆球画面 -> 关掉摄像头 -> run_agent.sh（平时的程序和设置）-> 人确认 -> 记一行 results.csv。
怎么数由 rules.py 决定；这里只记发生了什么。冻结以后，程序、模型、计划和定义都不能变。
摆球画面用的是正式测试那一套（~/three_balls/formal，没有改动）。
"""

import csv
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT, THREE_BALLS = HERE.parents[2], Path.home() / "three_balls"
# 每次测试的计划、冻结和成绩分开放。第 1 次：标签 round-test-2026-12-26；第 2 次：round-test-2，停在第 7 轮；现在是第 3 次
TEST = os.environ.get("ROUND_TEST", "3")
END = {"1": "", "2": "_2", "3": "_3"}[TEST]
FOLDER = Path(os.environ.get("ROUND_FOLDER", ROOT / f"outputs/round_test{END}"))
FREEZE = Path(os.environ.get("ROUND_FREEZE", HERE / f"freeze{END}.json"))
PLAN = HERE / f"plan{END}.json"
sys.path[:0] = [str(HERE), str(THREE_BALLS / "formal")]
import rules  # noqa: E402

NAMES = {"pink": "粉球", "blue": "蓝球", "green": "绿球"}
REGIONS = {"near": "近", "middle": "中", "far": "远"}
PRACTICE = "练习"
# 单独试以前出过问题的地方，逐步模式，不算成绩：（记录放在哪里，计划，轮，按什么顺序收哪些球）
TRIALS = {
    "第7轮": ("seven", "plan.json", "7", ["green"]),  # 第 1 次测试：手指压在球上
    "第5轮": ("five", "plan_2.json", "5", ["green"]),  # 第 2 次测试：模型停着不动
    "第7轮蓝球": ("seven_blue", "plan_2.json", "7", ["blue"]),  # 第 2 次测试：放进去了，没认出收完
    # 绿球在以前的回家路线上，最后收，所以手臂要从它上面回家两次
    "回家路线": ("way_home", "plan.json", "4", ["pink", "blue", "green"]),
}
# 没有正常收完时，人选的原因。值是它属于哪一类
OUTSIDE, CAMERA, SYSTEM = "外来的意外", "摄像头自己断开", "系统自己的问题"
CAUSES = {
    "1": ("人、猫或别的东西不小心碰到了", OUTSIDE), "2": ("外面停电", OUTSIDE),
    "3": ("摄像头自己断开", CAMERA), "4": ("其他，比如夹不住、认错球、卡住、停下来叫人、程序出错", SYSTEM),
}  # fmt: skip
TOUCHED = {"1": "没有", "2": "不小心碰到", "3": "故意帮忙"}
FIELDS = [
    "轮", "编号", "提交", "粉球", "蓝球", "绿球", "粉球次数", "蓝球次数", "绿球次数", "叫人", "人停下", "碰过", "原因类别", "原因",
    "合拢检查挪手", "秒", "松力", "摆放误差cm", "桌垫亮度", "盒子亮度", "红蓝比", "备注",
]  # fmt: skip


# ---------- 冻结 ----------


def prints() -> dict[str, str]:
    """冻结以后不能变的文件。"""
    plan = json.loads(PLAN.read_text())
    model = THREE_BALLS / "train" / plan["model"] / f"checkpoints/{plan['checkpoint']:06d}/pretrained_model"
    files = [
        *sorted(p for p in (ROOT / "src").rglob("*") if p.suffix in (".py", ".json")),
        *(ROOT / "scripts" / n for n in ("run_agent.py", "run_agent.sh", "run_round_test.sh")),
        PLAN, HERE / "rules.py", HERE / "round_test.py",
        *sorted((THREE_BALLS / "mark").glob("*.py")), THREE_BALLS / "mark/targets.json",
        *(THREE_BALLS / n for n in ("env.sh", "layout_view.py", "formal/place.py", "formal/pose.py", "check_retry/light.py")),
        *sorted(p for p in model.iterdir() if p.is_file()),
    ]  # fmt: skip
    return {str(p.relative_to(Path.home())): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def check_rules() -> None:
    for name, allowed in rules.CHOICES.items():
        if getattr(rules, name) not in allowed:
            raise SystemExit(f"rules.py 里的 {name} 要写成：{' 或 '.join(allowed)}。")


def freeze() -> None:
    if FREEZE.exists():
        raise SystemExit("已经冻结过了。")
    check_rules()
    files = [str(Path.home() / p) for p in prints() if (Path.home() / p).is_relative_to(ROOT)]
    if git("status", "--porcelain", "--", "src", *files):
        raise SystemExit("要冻结的文件里还有没提交的改动。先提交，再冻结。")
    FREEZE.write_text(json.dumps({"commit": git("rev-parse", "HEAD"), "sha256": prints()}, indent=1, ensure_ascii=False) + "\n")
    print("冻结好了。从现在起，程序、模型、计划和定义都不能再改。")


def still_frozen() -> None:
    if not FREEZE.exists():
        raise SystemExit("还没有冻结，不能开始正式测试。可以先用“练习”走一遍流程。")
    then, now = json.loads(FREEZE.read_text())["sha256"], prints()
    if changed := sorted(k for k in {*then, *now} if then.get(k) != now.get(k)):
        raise SystemExit(f"冻结以后，这些文件变了：{'、'.join(changed)}。先不要继续，告诉 Claude。")


# ---------- 记录 ----------


def read(folder: Path) -> list[dict]:
    file = folder / "results.csv"
    if not file.exists():
        return []
    with open(file, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def add(folder: Path, row: dict) -> None:
    rows, temporary = [*read(folder), row], folder / "results.tmp"
    with open(temporary, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, folder / "results.csv")


def save(file: Path, data: dict) -> None:
    temporary = file.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(temporary, file)


def ask(question: str, allowed) -> str:
    while (answer := input(f"{question} ").strip().lower()) not in allowed:
        print("请输入：" + "、".join(k or "Enter" for k in allowed))
    return answer


def facts(run: Path) -> dict | None:
    """从 Agent 的日志里读这一轮发生了什么。手臂没有动过就返回 None。"""
    lines = []
    for text in (run / "log.jsonl").read_text().splitlines():
        try:
            lines.append(json.loads(text))
        except json.JSONDecodeError:
            pass  # 突然断电时，最后一行可能只写了一半
    tools = [x for x in lines if "tool" in x]
    if not tools:
        return None
    end = next((x for x in lines if "places" in x), {})
    scene = {}
    for x in tools:
        scene |= x.get("scene") or {}
    # 正常结束就用最后的次数；中途断掉就自己数，正在做的那一次没有记下来
    order = iter(NAMES)
    tries, color = dict.fromkeys(NAMES, 0), next(order)
    for x in tools:
        if x["tool"] == "pick_and_place" and color:
            tries[color] += 1
            if x["status"] == "ok":
                color = next(order, None)
    return {
        "finished": bool(end), "done": end.get("done", False), "help": end.get("help", ""), "stopped": end.get("stopped", False),
        "places": end.get("places") or {c: scene.get(c, "unknown") for c in NAMES}, "tries": end.get("tries") or tries,
        "confirmed": end.get("confirmed", []), "seconds": lines[-1]["time"] - tools[0]["time"] + tools[0]["seconds"],
        "moves": sum(x.get("check") in ("step", "UP") for x in lines),
        "release": next((x["release"] for x in lines if "release" in x), ""),
    }  # fmt: skip


def confirm(name: str, run: Path, seen: dict, now: dict) -> dict:
    """人确认这一轮的结果。问题和怎么算成功无关，只问发生了什么。"""
    print(f"\n—— 第 {name} 轮，{run.name} ——")
    inside = [c for c in NAMES if seen["places"][c] == "in_box" or c in seen["confirmed"]]
    text = "、".join(NAMES[c] for c in inside) or "没有球"
    if ask(f"程序认为在盒子里的是：{text}。和你看到的一样吗？(y/n)", ("y", "n")) == "n":
        while True:
            answer = input("哪些球真的在盒子里？比如 粉蓝；一个都没有就输入 无： ").strip()
            if answer == "无" or answer and set(answer) <= set("粉蓝绿"):
                break
        inside = [c for c in NAMES if NAMES[c][0] in answer]
    print("有没有人或猫碰过球、盒子、桌垫或手臂？  1 没有   2 不小心碰到   3 故意帮忙")
    touched = TOUCHED[ask("输入数字：", TOUCHED)]
    kind = cause = note = ""
    if touched == TOUCHED["2"]:
        kind, cause = OUTSIDE, CAUSES["1"][0]
    elif len(inside) < 3 or not seen["done"]:
        print("没有正常收完，是什么原因？\n" + "\n".join(f"  {k} {v[0]}" for k, v in CAUSES.items()))
        cause, kind = CAUSES[ask("输入数字：", CAUSES)]
    if kind:
        while not (note := input("用一句话写下发生了什么： ").strip()):
            pass
    light = now.get("light", {})
    return {
        "轮": name, "编号": run.name, "提交": now["commit"],
        **{NAMES[c]: "在盒子里" if c in inside else "不在" for c in NAMES},
        **{f"{NAMES[c]}次数": seen["tries"][c] for c in NAMES},
        "叫人": seen["help"], "人停下": "是" if seen["stopped"] else "否", "碰过": touched, "原因类别": kind, "原因": cause,
        "合拢检查挪手": seen["moves"], "秒": round(seen["seconds"], 1), "松力": seen["release"] or "日志里没有",
        "摆放误差cm": max(now["placed_cm"].values()), "桌垫亮度": light.get("mat"), "盒子亮度": light.get("box"),
        "红蓝比": light.get("warm"), "备注": note,
    }  # fmt: skip


def judge_open(folder: Path) -> list[dict]:
    """还没有记结果的那一轮。上次中途停下的也在这里补上。"""
    current = folder / "current.json"
    if not current.exists():
        return []
    now, known, rows = json.loads(current.read_text()), {r["编号"] for r in read(folder)}, []
    for run in sorted((folder / "runs").glob("2*")):
        if run.name < now["since"] or run.name in known or not (run / "log.jsonl").exists():
            continue
        if seen := facts(run):
            row = confirm(now["round"], run, seen, now)
            add(folder, row)
            rows.append(row)
            print(f"记下了：{verdict(row)}。")
    return rows


# ---------- 怎么数 ----------

WIN, LOSS, ASKED, REDO, LEFT_OUT = "成功", "失败", "叫人", "意外，重做", "意外，不算"


def all_in(row: dict) -> bool:
    return all(row[n] == "在盒子里" for n in NAMES.values())


def first_try(row: dict, name: str) -> bool:
    return row[name] == "在盒子里" and int(row[f"{name}次数"]) == 1


def verdict(row: dict) -> str:
    """一轮算什么。只看 results.csv 里的一行和 rules.py。"""
    kind = row["原因类别"]
    if kind == OUTSIDE or kind == CAMERA and rules.CAMERA_LOST == "算意外":
        return {"重做": REDO, "算失败": LOSS, "不算": LEFT_OUT}[rules.ACCIDENT]
    if all_in(row) and row["碰过"] == TOUCHED["1"]:
        good = rules.ROUND_SUCCESS == "收完" or all(first_try(row, n) for n in NAMES.values())
        return WIN if good else LOSS
    if row["叫人"] and row["人停下"] == "否" and row["碰过"] == TOUCHED["1"] and rules.ASKING == "单独算":
        return ASKED
    return LOSS


def wilson(right: int, total: int) -> str:
    """95% 区间。"""
    if not total:
        return "0/0"
    z, share = 1.96, right / total
    middle = (share + z * z / 2 / total) / (1 + z * z / total)
    half = z / (1 + z * z / total) * math.sqrt(share * (1 - share) / total + z * z / 4 / total / total)
    return f"{right}/{total}（95% 区间 {max(0.0, middle - half):.0%} 到 {min(1.0, middle + half):.0%}）"


def finished(folder: Path) -> set[str]:
    return {r["轮"] for r in read(folder) if verdict(r) != REDO}


def summary(plan: dict, folder: Path) -> str:
    rows, names = read(folder), [n for n in plan["layouts"] if n != PRACTICE]
    redone = [r for r in rows if verdict(r) == REDO]
    lines = [f"做完 {len(finished(folder))}/{len(names)} 轮。因为外来意外重做 {len(redone)} 次。"]
    lines += [f"  第 {r['轮']} 轮重做，原因：{r['原因']}；{r['备注']}" for r in redone]
    if len(finished(folder)) < len(names):
        return "\n".join([*lines, "全部做完以后再算成功率。"])
    rows = [r for r in rows if verdict(r) not in (REDO, LEFT_OUT)]
    lines.append(f"\n整轮成功：{wilson(sum(verdict(r) == WIN for r in rows), len(rows))}")
    if rules.ASKING == "单独算":
        lines.append(f"叫人：{sum(verdict(r) == ASKED for r in rows)} 轮")
    balls = [(r, c, n) for r in rows for c, n in NAMES.items()]
    clean = [(r, c, n) for r, c, n in balls if r["碰过"] == TOUCHED["1"]]  # 有人帮忙的那一轮，球不算收好
    good = [(r, c, n) for r, c, n in clean if r[n] == "在盒子里"]
    once = [b for b in good if first_try(b[0], b[2])]
    lines += [
        f"球在盒子里：{wilson(len(good), len(balls))}",
        f"  第一次就成功：{len(once)} 个；重试救回来：{len(good) - len(once)} 个",
        f"  没有收好：{len(balls) - len(good)} 个，其中还没轮到的 {sum(int(r[f'{n}次数']) == 0 and r[n] != '在盒子里' for r, _, n in balls)} 个",
        f"停下来叫人：{sum(bool(r['叫人']) and r['人停下'] == '否' for r in rows)} 轮；人按停：{sum(r['人停下'] == '是' for r in rows)} 轮；"
        f"摄像头断开：{sum(r['原因类别'] == CAMERA for r in rows)} 轮；故意帮忙：{sum(r['碰过'] == TOUCHED['3'] for r in rows)} 轮",
    ]
    for title, groups in (("按颜色", NAMES), ("按距离", REGIONS)):
        cells = []
        for key, name in groups.items():
            part = [b for b in balls if key in (b[1], plan["layouts"][b[0]["轮"]]["region"][b[1]])]
            cells.append(f"{name} {sum(b in good for b in part)}/{len(part)}")
        lines.append(f"{title}：" + "，".join(cells))
    if won := [float(r["秒"]) for r in rows if verdict(r) == WIN]:
        lines.append(f"成功的一轮用时：中位数 {np.median(won):.0f} 秒，最长 {max(won):.0f} 秒")
    lines += [f"  第 {r['轮']} 轮{verdict(r)}：{r['原因']}；{r['备注']}" for r in rows if verdict(r) != WIN]
    lines.append("注意：轮数不多，所以区间很宽。球之间至少隔 6 cm，都在录制过的范围里；同一轮的三个球也不是完全独立的。")
    return "\n".join(lines)


# ---------- 一轮一轮做 ----------


def light_of(frame: np.ndarray) -> dict:
    """摆好球时的灯光，超出录制范围就提醒。frame 是 BGR。"""
    spec = importlib.util.spec_from_file_location("light", THREE_BALLS / "check_retry/light.py")
    light = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(light)
    rgb = frame[..., ::-1].copy()
    for text in light.warnings(rgb, None):
        print(f"注意灯光：{text}")
    return {k: None if math.isnan(v) else round(v, 2) for k, v in light.measure(rgb).items()}


def prepare(folder: Path, view) -> dict:
    """第一次运行：看相机和盒子，把它们的位置记下来。以后每一轮都和这时比。"""
    file = folder / "setup.json"
    if not file.exists():
        print("先检查相机和盒子。桌垫按尺寸放好：短边贴桌边，离桌边 22.2 cm。球和手先移开。")
        answer = view("准备：相机和盒子")
        if answer is None:
            raise SystemExit("窗口关了，没有开始。")
        frame, check = answer
        cv2.imencode(".png", frame)[1].tofile(folder / "setup.png")
        save(file, {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "camera": check.camera.tolist(), "things": check.things.tolist()})
        print("记下了。测试中不要动相机、桌垫和盒子。")
    return json.loads(file.read_text())


def run_round(plan: dict, folder: Path, setup: dict, name: str, title: str, view) -> None:
    layout = plan["layouts"][name]["balls_cm"]
    print(f"\n===== {title} =====\n把盒子清空，手臂放在起始姿势。在窗口里把三个球放进各自的圈，都变绿以后手移开，按 Enter。")
    answer = view(title, np.array(setup["camera"]), np.array(setup["things"]), layout)
    if answer is None:
        raise SystemExit("窗口关了。再运行一次，会从这一轮继续。")
    frame, check = answer
    since = time.strftime("%Y%m%d_%H%M%S")
    cv2.imencode(".png", frame)[1].tofile(folder / f"placed_{name}_{since}.png")
    save(folder / "current.json", {"round": name, "since": since, "commit": git("rev-parse", "--short", "HEAD"),
                                   "placed_cm": check.away_cm, "light": light_of(frame)})  # fmt: skip
    command = ["bash", str(ROOT / "scripts/run_agent.sh"), "--model", plan["model"], "--checkpoint", str(plan["checkpoint"]),
               "--output", str(folder / "runs")]  # fmt: skip
    before = signal.signal(signal.SIGINT, lambda *_: None)  # Ctrl+C 只交给 run_agent，它会停住手臂
    try:
        subprocess.run(command, check=False)
    finally:
        signal.signal(signal.SIGINT, before)


def try_one(folder: Path, setup: dict, view, file: str, name: str, colors: list) -> None:
    """这些球放在那一轮的位置，按顺序收，逐步模式。别的球先放进盒子。"""
    others, balls = "和".join(n for c, n in NAMES.items() if c not in colors), "、".join(NAMES[c] for c in colors)
    first, where = (f"先把{others}放进盒子，", f"（{others}在盒子里）") if others else ("盒子清空，", "")
    print(f"\n===== 单独试第 {name} 轮的{balls}，不算成绩 =====\n{first}手臂放在起始姿势。再把{balls}放进圈，变绿以后手移开，按 Enter。")
    goals = json.loads((HERE / file).read_text())["layouts"][name]["balls_cm"]
    if view(f"第 {name} 轮的{balls}{where}", np.array(setup["camera"]), np.array(setup["things"]), {c: goals[c] for c in colors}) is None:
        raise SystemExit("窗口关了，没有开始。")
    plan = json.loads(PLAN.read_text())
    before = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        subprocess.run(["bash", str(ROOT / "scripts/run_agent.sh"), *(NAMES[c][0] for c in colors), "--step", "--model", plan["model"], "--checkpoint",
                        str(plan["checkpoint"]), "--output", str(folder / "runs")], check=False)  # fmt: skip
    finally:
        signal.signal(signal.SIGINT, before)


def window(title, camera=None, things=None, layout=None):
    """正式测试的摆球画面，只改了准备画面里的一句话。"""
    import place

    original = place.check_setup

    def check_setup(frame):
        check = original(frame)
        check.lines = [(text.replace("18 次都用", "每一轮都用"), color) for text, color in check.lines]
        return check

    place.check_setup = check_setup
    try:
        return place.window(title, camera, things, layout)
    finally:
        place.check_setup = original


def main(view=window) -> None:
    plan, what = json.loads(PLAN.read_text()), sys.argv[1:]
    check_rules()
    if what == ["冻结"]:
        return freeze()
    if what == ["统计"]:
        return print(summary(plan, FOLDER))
    if what not in ([], [PRACTICE], *([t] for t in TRIALS)):
        raise SystemExit(f"用法：run_round_test.sh，后面可以加 {'、'.join(TRIALS)}、练习、统计 或 冻结。")
    if what and what[0] in TRIALS:
        place, *ball = TRIALS[what[0]]
        folder = FOLDER / place
        (folder / "runs").mkdir(parents=True, exist_ok=True)
        return try_one(folder, prepare(folder, view), view, *ball)
    practice = what == [PRACTICE]
    folder = FOLDER / "practice" if practice else FOLDER
    if not practice:
        still_frozen()
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    judge_open(folder)
    setup = prepare(folder, view)
    if practice:
        run_round(plan, folder, setup, PRACTICE, "练习一轮，不算成绩", view)
        if not judge_open(folder):
            print("手臂没有开始动，所以没有记录。")
        return None
    names = [n for n in plan["layouts"] if n != PRACTICE]
    while name := next((n for n in names if n not in finished(folder)), None):
        still_frozen()
        again = any(r["轮"] == name for r in read(folder))
        run_round(plan, folder, setup, name, f"第 {name}/{len(names)} 轮{'（重做）' if again else ''}", view)
        if not judge_open(folder):
            print("手臂没有开始动，所以不算一轮。")
        if len(finished(folder)) < len(names) and ask("Enter 做下一轮，q 先停下（以后可以接着做）", ("", "q")) == "q":
            break
    print("\n" + summary(plan, folder))
    return None


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n停下了。再运行一次会接着做。")
