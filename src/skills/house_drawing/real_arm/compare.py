"""几次真机记录对比：误差、静止时间、跳动、摆动，并画图。"""

import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from arm import RAD
from paths import LOGS, record
from shake import swings
from so101_house.kinematics import Kinematics

k = Kinematics(0.0)
ims = []
T = {
    "run1_p16.npz": "1: P=16",
    "run2_p32.npz": "2: P=32",
    "run3_p32_newcal.npz": "3: P=32, new cal",
    "run4_p32_newcal_near.npz": "4: P=32, new cal, near place",
    "run5_p32_newcal_near_corr.npz": "5: as 4, correction 0.75",
}
for f in T:
    L = np.load(record(f))
    d = L["phase"] == "draw"
    q, r, P = L["q_meas"][d], L["q_ref"][d], L["p_des"][d]
    X = np.array([k.pose(a)[0] for a in q])
    e = np.linalg.norm(X - P, axis=1) * 1000
    de = np.degrees(np.abs(q - r))
    print(
        f"\n{f}: mean {e.mean():.2f} rms {np.sqrt((e**2).mean()):.2f} p95 {np.percentile(e, 95):.2f} max {e.max():.2f} @ {e.argmax() * 0.02:.1f}s  >5mm {(e > 5).sum() * 0.02:.2f}s; vertical rms {np.sqrt(((X - P)[:, 2] ** 2).mean()) * 1000:.2f}"
    )
    hi = np.flatnonzero(np.diff(np.r_[0, e > 4, 0]))
    print(
        " >4mm bursts:",
        [
            (
                round(a * 0.02, 1),
                round((b - a) * 0.02, 2),
                round(float(e[a:b].max()), 1),
                "vert %+.1f" % ((X - P)[a + e[a:b].argmax(), 2] * 1000),
                "ticks",
                ((q - r)[a + e[a:b].argmax()] / RAD).round().astype(int).tolist(),
            )
            for a, b in zip(hi[::2], hi[1::2])
        ],
    )
    print(" joint mean", de.mean(0).round(2), "max", de.max(0).round(2))
    st, jp = [], []
    for c in range(5):
        y = np.rint(q[:, c] / RAD)
        s = np.flatnonzero(np.diff(np.r_[0, (np.diff(y) == 0).astype(int), 0]))
        R = [(i, j) for i, j in zip(s[::2], s[1::2]) if j - i >= 10]
        st.append(round(sum(j - i for i, j in R) / len(y) * 100))
        jp.append(int(np.median([abs(y[min(j + 5, len(y) - 1)] - y[j]) for i, j in R])))
    print(" still %", st, "jump ticks", jp)
    A = L["q_meas"] / RAD
    print(
        " max swings/s >=4 ticks",
        [max(swings(A[i : i + 50, c], 4) for i in range(0, len(A) - 50, 5)) for c in range(5)],
        "(stop at 5)",
    )
    if "current" in L:
        I = L["current"]
        print(
            " current max",
            I.max(0).round(2),
            "max swings/s >=0.25A",
            [
                max(swings(I[i : i + 50, c], 0.25) for i in range(0, len(I) - 50, 5))
                for c in range(5)
            ],
        )
    im = Image.new("RGB", (700, 820), "white")
    D = ImageDraw.Draw(im)
    m = lambda A: [(350 - a[1] * 7000, 780 - (a[0] - P[:, 0].min() + 0.01) * 7000) for a in A]
    D.line(m(P), fill=(170, 170, 170), width=5)
    D.line(m(X), fill=(210, 30, 30), width=2)
    D.text((20, 14), T[f], fill="black", font_size=32)
    ims.append(im)
o = Image.new("RGB", (700 * len(ims), 820))
[o.paste(i, (700 * n, 0)) for n, i in enumerate(ims)]
o.save(LOGS / "compare_runs.png")
