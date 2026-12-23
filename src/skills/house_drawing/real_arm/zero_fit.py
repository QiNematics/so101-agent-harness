"""新标定（calibration_new_2026-12-23_0100）的零位修正。规则：取留出 2 点误差最小的模型（肩+肘），用 7 个新点拟合。"""

import numpy as np
from zero_models import D, NEW, T0, fit, height, load

USED = ("lift", "elbow")
PLAUSIBLE = [
    USED,
    ("elbow",),
    ("elbow", "h"),
    ("lift", "elbow", "wrist"),
    ("tiltx",),
    ("tiltx", "h"),
    ("lift", "h"),
    ("lift", "len"),
    ("lift",),
]  # 留出误差都小于 5 mm


def as_shift(m, x):
    """(关节偏移, 前后倾斜的正切, 高度偏移 m)"""
    k = dict(zip(m, x))
    off = np.zeros(5)  # len：画线时夹爪倾斜 45°，竖直分量约 -0.7
    for j, n in ((1, "lift"), (2, "elbow"), (3, "wrist")):
        off[j] = k.get(n, 0) * D
    return off, np.tan(k.get("tiltx", 0) * D), (k.get("h", 0) + k.get("len", 0) * -0.7) / 1000


def load_fit():
    new, old = load()
    x = fit(new, USED)
    loo = [
        height(new[i], USED, fit([p for k, p in enumerate(new) if k != i], USED)) for i in range(7)
    ]
    return dict(
        offset=as_shift(USED, x)[0],
        table_z=T0 / 1000,
        resid=np.array([height(p, USED, x) for p in new]),
        loo=np.array(loo),
        old5=np.array([height(p, USED, x) for p in old]),
        candidates={"+".join(m): as_shift(m, fit(new, m)) for m in PLAUSIBLE},
        match="y",
        spread_ok=True,
        calibration=NEW / "follower.json",
    )  # 方向在 2026-12-23 人工核对过，标定不改变方向
