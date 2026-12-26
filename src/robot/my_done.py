"""这个球收完了没有。is_done 是 Qi 写的（2026-12-26），原样抄自 ~/projects/practice/is_done.py。

模型夹着球去放的时候，程序每隔几拍记一帧，放进列表 frames，最新的在最后。每一帧是一个字典：
    {"ball_in_box": True, "arm_away": True}
    ball_in_box  前方相机看到这个球在盒子的黄框里。看不清、被挡住，都算 False
    arm_away     手臂已经离开盒子上方
返回 True，这次抓取就到此结束。规则：最近 3 帧两项都是 True。
以前的办法（robot/marked_act.py 里的 Finished）还留着，两个里有一个说收完就结束。
结束以后，工具还会重新看一次球是不是真的在盒子里。
"""


def is_done(frames):
    stop_frame = 0
    for c in frames[-3:]:
        if c["ball_in_box"] == True:
            if c["arm_away"] == True:
                stop_frame = stop_frame + 1
    if stop_frame == 3:
        return True
    else:
        return False
