import sys
from screen import *

t1 = dict(path=("trap", 0.01, 0.1))
V = {
    "现在": {},
    "比例1": dict(kp=1),
    "比例1.5": dict(kp=1.5),
    "前馈1": dict(ff=1),
    "匀速": t1,
    "比例1+前馈1": dict(kp=1, ff=1),
    "比例1+前馈.7": dict(kp=1, ff=0.7),
    "比例1+匀速": dict(t1, kp=1),
    "比例1+前馈1+匀速": dict(t1, kp=1, ff=1),
}
M = {
    "a": (
        "动力学模型，新条件",
        ["standard", "near"],
        [dict(c, dyn=1) for c in conds(10, 100, 0.25, 0.25)],
    ),
    "b": (
        "动力学模型，多延迟 20 ms",
        ["near"],
        [dict(c, dyn=1, delay=1) for c in conds(10, 200, 0.25, 0.25)],
    ),
    "c": (
        "动力学模型，舵机刚度 1.4 倍、摩擦更强且更突然",
        ["near"],
        [dict(c, dyn=1, kn=1.4, vs=0.015) for c in conds(10, 300, 0.35, 0.25)],
    ),
    "d": (
        "准静态模型，新条件，控制器以为的摩擦偏大 40%",
        ["standard", "near"],
        [dict(c, know=1.4) for c in conds(10, 400, 0.25, 0.25)],
    ),
    "e": ("P=16", ["near"], [dict(c, dyn=1) for c in conds(6, 500, 0.25, 0.25)]),
}
if __name__ == "__main__":
    n, p, c = M[sys.argv[1]]
    t = time.time()
    print("==", n)
    compare(V, p, c, 1 if sys.argv[1] == "e" else 2, 9)
    print("用时", round(time.time() - t))
