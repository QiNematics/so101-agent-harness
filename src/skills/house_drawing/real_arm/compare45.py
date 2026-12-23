"""第 4 次（原控制器）和第 5 次（比例修正 0.75）对比，同一位置、同一标定。"""

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "algo"))
from paths import record
import numpy as np
from sim import real, KEYS, RAD
from shake import swings

F = {"第4次": "run4_p32_newcal_near", "第5次": "run5_p32_newcal_near_corr"}
M = {}
for n, f in F.items():
    m = M[n] = real(f, "near", 2)
    L = np.load(record(f"{f}.npz"))
    d = L["phase"] == "draw"
    q = L["q_meas"] / RAD
    e = np.degrees(L["q_meas"][d] - L["q_ref"][d])
    I = L["current"]
    print(
        n,
        " ".join(f"{k} {m[k]:.2f}" for k in KEYS),
        "| 静止%",
        np.round(m["still"]).astype(int),
        "平均",
        round(np.mean(m["still"])),
        "跳",
        m["jump"],
    )
    print(
        "   关节误差 平均°",
        np.abs(e).mean(0).round(3),
        "最大°",
        np.abs(e).max(0).round(2),
        "RMS°",
        np.sqrt((e**2).mean(0)).round(3),
        "| 峰值电流",
        I.max(0).round(2),
        "画线时均值",
        I[d].mean(0).round(3),
    )
    for ph in ("test", "draw", "all"):
        s = (L["phase"] == ph) | (ph == "all")
        a = q[s]
        b = I[s]
        print(
            "   ",
            ph,
            "1 秒内最多摆动 (≥4刻度)",
            [
                max(swings(a[i : i + 50, k], 4) for i in range(0, max(1, len(a) - 50)))
                for k in range(5)
            ],
            "(≥3刻度)",
            [
                max(swings(a[i : i + 50, k], 3) for i in range(0, max(1, len(a) - 50)))
                for k in range(5)
            ],
            "电流",
            [
                max(swings(b[i : i + 50, k], 0.25) for i in range(0, max(1, len(b) - 50)))
                for k in range(5)
            ],
        )
    t = np.r_[0, np.cumsum(np.full(d.sum() - 1, 0.02))]
    y = np.rint(q[d])
    print(
        "    每关节往返总路程/目标路程",
        (
            np.abs(np.diff(y, axis=0)).sum(0)
            / (np.abs(np.diff(L["q_ref"][d], axis=0)).sum(0) / RAD)
        ).round(2),
    )
a, b = M["第4次"], M["第5次"]
print(
    "变化%",
    {
        k: round(100 * (b[k] / a[k] - 1))
        for k in ("rms", "max", "con", "cmax", "jag", "eff", "effr", "cmdv")
    },
)
