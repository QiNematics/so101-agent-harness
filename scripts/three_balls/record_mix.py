"""轮换颜色录制：每个摆法三种颜色各录一段。由 record_mix.sh 调用。

只替换 lerobot-record 的 record_loop，让每一段用自己的指令；其余行为不变。
"""

import itertools
import os
import random

import lerobot.scripts.lerobot_record as rec

COLORS = {"pink": "粉球", "blue": "蓝球", "green": "绿球"}


def make_order(layouts: int, seed: int | None = None) -> list[str]:
    """每个摆法三种颜色各一次；六种先后顺序轮流出现。"""
    rng = random.Random(seed)
    order: list[str] = []
    perms: list[tuple[str, ...]] = []
    for _ in range(layouts):
        if not perms:
            perms = list(itertools.permutations(COLORS))
            rng.shuffle(perms)
        order.extend(perms.pop())
    return order


def task(color: str) -> str:
    return f"Put the {color} ball into the box"


def banner(text: str) -> None:
    print(f"\n{'=' * 60}\n  {text}\n{'=' * 60}\n", flush=True)


def install(order: list[str]) -> None:
    original = rec.record_loop
    state = {"first": None, "index": 0}

    def loop(*args, **kwargs):
        dataset = kwargs.get("dataset")
        if dataset is not None:  # 正在录
            if state["first"] is None:
                state["first"] = dataset.num_episodes
            state["index"] = dataset.num_episodes - state["first"]
            color = order[state["index"]]
            kwargs["single_task"] = task(color)
            banner(f"正在录第 {state['index'] + 1}/{len(order)} 段：夹【{COLORS[color]}】")
        else:  # 整理时间
            again = kwargs["events"]["rerecord_episode"]
            index = state["index"] if again else state["index"] + 1
            name = COLORS[order[index]]
            rec.log_say(f"Next: {order[index]}")
            if again:
                banner(f"没在录。三个球放回原位，重录【{name}】，摆好按 n")
            elif index % len(COLORS) == 0:
                banner(f"没在录。换一个新摆法，下一段夹【{name}】，摆好按 n")
            else:
                banner(f"没在录。球放回原位，摆法不变，下一段夹【{name}】，摆好按 n")
        return original(*args, **kwargs)

    rec.record_loop = loop


if __name__ == "__main__":
    layouts = int(os.environ["LAYOUTS"])
    order = make_order(layouts)
    print(f"{layouts} 个摆法，每个摆法三种颜色各录一段，共 {len(order)} 段：")
    for i in range(0, len(order), len(COLORS)):
        print(f"  摆法 {i // len(COLORS) + 1}：" + "、".join(COLORS[c] for c in order[i : i + len(COLORS)]))
    input(f"\n启动后立刻开始录第一段，夹【{COLORS[order[0]]}】。安全检查做完、主臂扶稳后按回车……")
    install(order)
    rec.main()
