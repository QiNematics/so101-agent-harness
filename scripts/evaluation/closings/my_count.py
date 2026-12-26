"""留给 Qi 写的一小块：数一数，球在某个深度范围里时，夹住了几次。

closings.csv 有 354 次合拢。x 是合拢前球在腕部画面里的横向像素，越大越靠夹爪根部；held 是有没有夹住。
补全 count_held，然后：
    scripts/test_without_hardware.sh -k CountHeld     测试会从“跳过”变成“通过”
    python3 scripts/evaluation/closings/my_count.py   打印真实数据的结果
想一想：把 505 换成 500 或 510，结论还一样吗？每一格有多少次，够不够下结论？
这个函数不控制手臂，写错了也没有危险。
"""

import csv
from pathlib import Path


def read() -> list[dict]:
    """每次合拢一个字典，例如 {"x": 509, "held": False}。"""
    with open(Path(__file__).with_name("closings.csv"), newline="") as f:
        return [{"x": int(r["x"]), "held": r["held"] == "1"} for r in csv.DictReader(f)]


def count_held(closings: list[dict], low: int, high: int) -> tuple[int, int]:
    """只看 low < x <= high 的那些，返回（夹住几次，一共几次）。"""
    return None  # 从这里开始写


if __name__ == "__main__":
    for low, high in ((440, 470), (470, 490), (490, 505), (505, 520)):
        print(low, high, count_held(read(), low, high))
