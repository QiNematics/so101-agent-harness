"""独立检验：用画图记录拟合的摩擦模型，去预测延迟测量里的阶跃（拟合时没有用到）。"""

import os

[
    os.environ.setdefault(*x)
    for x in (("LAT", "0.01"), ("CAP", "521"), ("FIT", "fit_measured.json"))
]  # 实测值：总延迟约 10 ms，速度上限 521 刻度/秒
from fit import *


def go():
    D = [
        d for d in np.load(record("delay_1.npz"), allow_pickle=True)["data"] if d["kind"] == "step"
    ]
    F = json.load(open(__import__("pathlib").Path(__file__).with_name("fit_measured.json")))
    for k in range(5):
        p = np.array(F[str(k)][0])
        s = None
        out = {}
        for d in D:
            if d["joint"] != k:
                continue
            r = d["rows"]
            t0 = d["sends"][0, 0]
            c0, c1 = d["start"], d["sends"][0, 1]
            q0 = np.median(r[r[:, 0] < t0, 1])
            q1 = r[-1, 1]
            load0 = -np.median(r[r[:, 0] < t0, 3]) / 9.2 * 2  # 卡住时的力（P16 刻度）
            G0 = 2 * (c0 - q0) - load0
            s = Servo([q0], p[0], p[0] * p[1], p[2], 2, vmin=p[5])
            g = np.zeros(1) + G0
            s.step(c0, g)
            s.q = np.array([q0])
            s.d *= 0
            Y = [s.step(c1, g)[0] for _ in range(20)]
            out.setdefault(abs(d["par"]), []).append((abs(q1 - q0), abs(Y[-1] - q0)))
        print(
            ["pan", "lift", "elbow", "wrist", "roll"][k],
            {
                z: (
                    "真机移动",
                    round(float(np.mean([a[0] for a in v])), 1),
                    "模型",
                    round(float(np.mean([a[1] for a in v])), 1),
                    "RMS差",
                    round(float(np.sqrt(np.mean([(a[0] - a[1]) ** 2 for a in v]))), 1),
                )
                for z, v in sorted(out.items())
            },
        )


if __name__ == "__main__":
    go()
