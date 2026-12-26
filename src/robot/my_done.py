"""留给 Qi 写的一小块：这个球收完了没有。

模型夹着球去放的时候，程序每隔几拍记一帧，放进列表 frames，最新的在最后。每一帧是一个字典：
    {"ball_in_box": True, "arm_away": True}
    ball_in_box  前方相机看到这个球在盒子的黄框里。看不清、被挡住，都算 False
    arm_away     手臂已经离开盒子上方
返回 True，这次抓取就到此结束。规则和测试由 Qi 决定（在 ~/projects/practice 里先写好、测好，再抄到这里）。

现在返回 None，意思是“还没写”，程序只用以前的办法判断（robot/marked_act.py 里的 Finished）。
写错了也不会越过安全底线：结束以后，工具还会重新看一次球是不是真的在盒子里。
"""


def is_done(frames: list[dict]) -> bool | None:
    return None
