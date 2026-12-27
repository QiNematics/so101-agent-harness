"""判断一次运行做对了没有。标准在跑剩下的 8 条指令之前就定好了，看到结果以后不改。

    wanted   应该在盒子里的球，例如 {"blue", "green"}
    places   结束时每个球在哪里，例如 {"pink": "on_mat", "blue": "in_box", "green": "in_box"}

每个球只有一个问题：它在它该在的地方吗？
- 要收的球，必须在盒子里（in_box）。
- 不要收的球，必须还在垫子上（on_mat）。只检查要收的球不够：让它留下粉球，结果三个都收了，也是没听指令。
- 看不清（unknown）两边都不等于，所以自动算错。不能证明做对了，就不算做对。
全部球都对，才算做对；错一个，这次就算错。
"""


def right(wanted: set[str], places: dict[str, str]) -> bool:
    for ball, place in places.items():
        should_be = "in_box" if ball in wanted else "on_mat"
        if place != should_be:
            return False
    return True
