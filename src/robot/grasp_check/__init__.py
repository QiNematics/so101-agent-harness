"""合拢前检查。从训练线程的 ~/three_balls 复制过来，这样 Agent 的结果只取决于这个仓库。

- guard.py、arm.py、link.json、model.json：来自冻结的 check/（72 次对比测试用的那一版）。
  只有 guard.py 的一行 import 改成了相对导入。
- wrist.py：来自 check_retry/，多了“太亮发白的粉球也认得出”。这一点真机上还没用到过。

这里不改算法。Agent 需要的不同之处都在 ../checked_grasp.py。
"""
