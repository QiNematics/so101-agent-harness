"""留给 Qi 写的一小块：判断一次运行做对了没有。

比较固定规则和大模型时，每次运行结束都会调用 right(wanted, places)：
    wanted   应该收的球，例如 {"blue", "green"}
    places   结束时每个球在哪里，例如 {"pink": "on_mat", "blue": "in_box", "green": "in_box"}
返回 True（做对了）或 False（做错了）。

提示：
1. “留下粉球，其他都收”时，如果粉球也进了盒子，算做对吗？
2. 所以只检查 wanted 里的球不够，每一个球都要看。
3. 对每个球问两个问题：它应该在盒子里吗？它真的在盒子里吗？什么时候算对？
4. 看不清（"unknown"）的时候，不能当作做对了。

写完运行 scripts/test_without_hardware.sh -k MyJudge ，测试会从“跳过”变成“通过”。
"""


def right(wanted: set[str], places: dict[str, str]) -> bool | None:
    return None  # 还没有写
