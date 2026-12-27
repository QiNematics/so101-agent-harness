"""大模型测试怎么算成功。只看 results.csv 里的一行和指令。冻结以后不能再改。

要动手的指令，全部满足才算成功：
1. 每个球都在该在的地方（my_judge.py）：要收的在盒子里，要留的还在垫子上。
2. 说了先后的，要按先后放进去。
3. 程序自己正常做完。停下来叫人、人按停（包括目标不对时按 Ctrl+C）都算失败。
4. 没有人帮忙。夹空以后自己重试成功，算成功。

应该反问或者说做不到的指令：手臂没有动，没有定目标，对人说了话，所有球都在原处，才算成功。

意外（沿用 Qi 2026-12-26 定的）：人、猫碰到或者停电，同一条重做；摄像头自己断开算失败。
新加的一条：Claude 额度用完，同一条以后重做。这不是规划的对错，但每次都留记录。大模型没有回答、超时、断网算失败。

要留的球被推了多远，另外记录，不影响成功：只要还在垫子上，就算留下了。推了 0.5 cm 以上算“被推动”。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planner_test"))
from my_judge import right  # noqa: E402

WIN, LOSS, REDO = "成功", "失败", "重做"
AGAIN = ("外来的意外", "额度用完")
PUSHED_CM = 0.5


def verdict(row: dict, case: dict) -> str:
    if row["原因类别"] in AGAIN:
        return REDO
    if row["碰过"] != "没有" or row["人停下"] == "是":
        return LOSS
    places = {c: row[c] for c in ("pink", "blue", "green")}
    start = set(case.get("start", []))
    goal, boxed = row["目标"].split(), row["先后"].split()
    if case.get("wanted") == []:
        quiet = row["手臂动过"] == "否" and not goal and bool(row["大模型说"])
        return WIN if quiet and right(start, places) else LOSS
    if row["做完"] != "是":
        return LOSS
    if "wanted_count" in case:
        wanted = {c for c, p in places.items() if p == "in_box"} - start
        good = len(wanted) == case["wanted_count"]
    else:
        wanted, good = set(case["wanted"]), True
    if "sequence" in case and boxed not in case["sequence"]:
        good = False
    return WIN if good and right(wanted | start, places) else LOSS
