"""在假的桌面上试规划器：真的四个工具，假的手臂和球。不碰手臂、相机和显卡。

用法（在 ball-tools 文件夹里，用 lerobot071 的 python）：
    run_planner_test.py 登录              只看 claude 是不是用套餐登录的，不用额度
    run_planner_test.py 1 4 9             用大模型试第 1、4、9 条指令
    run_planner_test.py 1 4 --miss        第一次抓球故意没夹住，看它怎么办
    run_planner_test.py 1 4 --fixed       同样的指令，用固定规则（它听不懂指令，总是收三个）
结果写进 outputs/planner_test/。
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT)]
from my_judge import right  # noqa: E402

from agent.claude_cli import ClaudeCli  # noqa: E402
from agent.llm_planner import follow  # noqa: E402
from agent.planner import put_away  # noqa: E402
from agent.results import Color  # noqa: E402
from tests.agent.test_planner import Table  # noqa: E402

CASES = json.loads((HERE / "cases.json").read_text())["cases"]


class Timed:
    """记下每次回答用了几秒。"""

    def __init__(self, model):
        self.model, self.seconds = model, []

    def reply(self, *args):
        began = time.monotonic()
        try:
            return self.model.reply(*args)
        finally:
            self.seconds.append(round(time.monotonic() - began, 1))


def run(case: dict, model, miss: bool) -> dict:
    table = Table(*(["miss"] if miss else []))
    for c in case.get("start", []):
        table.move(Color(c))
    notes, facts = [], {}
    if model is None:
        report = put_away(table.tools, list(Color), my_rule=None)
    else:
        timed, before = Timed(model), len(getattr(model, "facts", []))
        report = follow(case["order"], table.tools, timed, note=notes.append)
        facts = {"goal": [c.value for c in report.goal], "said": report.said, "seconds": timed.seconds,
                 "tokens": [report.tokens_in, report.tokens_out], "use": getattr(model, "facts", [])[before:]}  # fmt: skip
    places = {c.value: p.value for c, p in table.real.items()}
    return {"order": case["order"], "wanted": case.get("wanted", case.get("wanted_count")), "places": places,
            "picked": [c.value for c in table.picked], "done": report.done, "help": report.help, **facts, "notes": notes}  # fmt: skip


def verdict(case: dict, places: dict) -> str:
    """只看球最后在哪里。先后顺序另外看。"""
    if "wanted_count" in case:  # “留一个，留哪个你定”：收哪几个都行，数对就行
        inside = {c for c, p in places.items() if p == "in_box"}
        good = len(inside) == case["wanted_count"] and right(inside, places)
    else:
        good = right({*case["wanted"], *case.get("start", [])}, places)
    return "对" if good else "错"


def main(model=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="+", help="登录，或者指令的编号")
    parser.add_argument("--miss", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/planner_test")
    args = parser.parse_args()
    if not args.fixed:
        model = model or ClaudeCli()
        try:
            model.check_login()
        except PermissionError as e:
            print(f"没有运行：{e}")
            return 1
        if args.what == ["登录"]:
            print("可以用：claude 已经用套餐登录。")
            return 0
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.what[0]}{'_fixed' if args.fixed else ''}.jsonl"
    for number in map(int, args.what):
        case = CASES[number - 1]
        row = {"case": number, "miss": args.miss, **run(case, None if args.fixed else model, args.miss)}
        row["verdict"] = verdict(case, row["places"])
        if "sequence" in case and row["picked"] != case["sequence"]:
            row["verdict"] = "错"  # 指令里说了先后
        with open(file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\n{number}. {row['order']}\n   目标 {row.get('goal')}  抓过 {row['picked']}  盒子里 {[c for c, p in row['places'].items() if p == 'in_box']}")
        print(f"   判断：{row['verdict']}  说：{row.get('said') or row['help']}")
        if not args.fixed:
            print(f"   {len(row['seconds'])} 次回答，每次 {row['seconds']} 秒，token {row['tokens']}")
            if row["help"] and not row.get("said"):
                break  # 出错就停，不再用额度
    print(f"\n记录在 {file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
