from screen import *

if __name__ == "__main__":
    t1 = dict(path=("trap", 0.01, 0.1))
    t2 = dict(path=("trap", 0.015, 0.1))
    V = {
        "现在": {},
        "只加比例1": dict(kp=1),
        "只加比例2": dict(kp=2),
        "只加比例3": dict(kp=3),
        "只加误差补偿1": dict(eps=1),
        "只加误差补偿1 宽6": dict(eps=1, w=6),
        "只加误差补偿1.5 宽6": dict(eps=1.5, w=6),
        "匀速+比例1": dict(t1, kp=1),
        "匀速+比例2": dict(t1, kp=2),
        "匀速+误差补偿1": dict(t1, eps=1),
        "匀速+误差补偿1 宽6": dict(t1, eps=1, w=6),
        "匀速+前馈1": dict(t1, ff=1),
        "匀速+比例1+前馈1": dict(t1, kp=1, ff=1),
        "匀速+比例2+前馈1": dict(t1, kp=2, ff=1),
        "比例1+前馈1": dict(kp=1, ff=1),
        "比例2+前馈1": dict(kp=2, ff=1),
        "匀速15+比例2": dict(t2, kp=2),
        "匀速15+比例2+前馈+粘性": dict(t2, kp=2, ff=1, vlag=1),
        "匀速+比例2+粘性": dict(t1, kp=2, vlag=1),
        "匀速+反馈8": dict(t1, fb=8),
        "匀速+反馈8+比例1": dict(t1, fb=8, kp=1),
        "匀速+反馈6+比例2": dict(t1, fb=6, kp=2),
    }
    compare(V, ["near"], conds(12, 0))
    print("\n命令多延迟 20 ms：")
    compare(
        {
            k: V[k]
            for k in (
                "现在",
                "只加比例1",
                "只加比例2",
                "只加比例3",
                "只加误差补偿1",
                "只加误差补偿1 宽6",
                "匀速+比例1",
                "匀速+比例2",
                "匀速+前馈1",
                "匀速+比例1+前馈1",
                "匀速+反馈8",
            )
        },
        ["near"],
        [dict(c, delay=1) for c in conds(12, 0)],
    )
