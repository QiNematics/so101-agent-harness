"""分析锯齿来源：分段误差、各关节贡献、停-跳、换向、积分。只读日志。"""

import sys
import numpy as np
from paths import record
from pathlib import Path
import arm
from arm import RAD
from so101_house.kinematics import Kinematics

L = np.load(record(sys.argv[1] if len(sys.argv) > 1 else "run1_p16.npz"))
k = Kinematics(0.0)
d = np.where(L["phase"] == "draw")[0]
ref, cmd, q = (L[n][d] for n in ("q_ref", "q_cmd", "q_meas"))
P = L["p_des"][d]
t = L["t"][d] - L["t"][d[0]]
X = np.array([k.pose(x)[0] for x in q])
e = (X - P) * 1000
n = np.linalg.norm(e, axis=1)
J = np.array([k.reduced_jacobian(x)[:3] for x in ref])
names = ["pan", "lift", "elbow", "wrist", "roll"]
v = np.linalg.norm(np.gradient(P, axis=0), axis=1)
corner = (
    [0]
    + [i for i in range(1, len(v) - 1) if v[i] <= v[i - 1] and v[i] < v[i + 1] and v[i] < 1e-5]
    + [len(v)]
)
b = [0]
[b.append(i) for i in corner if i - b[-1] > 50]
b[-1] = len(v)
S = ["bottom", "right", "top", "left", "diag up", "roof R", "roof L", "diag down"]
print("strokes", len(b) - 1)
for s, (i, j) in zip(S, zip(b[:-1], b[1:])):
    m = i + n[i:j].argmax()
    print(
        f"{s:10s} {t[i]:5.1f}-{t[j - 1]:5.1f}s mean {n[i:j].mean():.2f} max {n[m]:.2f} @ {t[m]:.2f}s rel {(m - i) / (j - i):.2f}"
    )
hi = n > 5
ed = np.flatnonzero(np.diff(np.r_[0, hi, 0]))
for i, j in zip(ed[::2], ed[1::2]):
    m = i + n[i:j].argmax()
    print(
        f" >5mm {t[i]:.2f}s dur {(j - i) * 20}ms peak {n[m]:.1f} xyz {e[m].round(1)} by joint(z,|xyz|)",
        {
            a: (
                round(float(J[m][2, c] * (q - ref)[m, c] * 1000), 1),
                round(float(np.linalg.norm(J[m][:, c] * (q - ref)[m, c]) * 1000), 1),
            )
            for c, a in enumerate(names)
        },
    )
er = q - ref
print(
    "joint contribution rms mm",
    {
        a: round(float(np.sqrt(((J[:, :, c] * er[:, c : c + 1] * 1000) ** 2).sum(1).mean())), 2)
        for c, a in enumerate(names)
    },
)
print("\nstick-jump: tick size deg", round(np.degrees(RAD), 3))
for c, a in enumerate(names):
    y = np.rint(q[:, c] / RAD)
    y -= y[0]
    dy = np.diff(y)
    # 静止段
    still = np.r_[0, np.abs(dy) <= 0, 0].astype(int)
    s = np.flatnonzero(np.diff(still))
    runs = [(i, j) for i, j in zip(s[::2], s[1::2]) if j - i >= 10]
    rdur = [(j - i) * 0.02 for i, j in runs]
    refmove = [abs(ref[min(j, len(ref) - 1), c] - ref[i, c]) / RAD for i, j in runs]
    cmdmove = [abs(cmd[min(j, len(ref) - 1), c] - cmd[i, c]) / RAD for i, j in runs]
    # 突跳：静止后 0.1s 内的位移
    jump = [abs(y[min(j + 5, len(y) - 1)] - y[j]) for i, j in runs]
    gap = [(cmd[min(j, len(ref) - 1), c] - q[min(j, len(ref) - 1), c]) / RAD for i, j in runs]
    vr = np.gradient(ref[:, c], 0.02)
    lag = np.median((cmd[:, c] - q[:, c]) / RAD)
    print(
        f"{a:6s} still>0.2s: {len(runs):3d}x, {sum(rdur) / t[-1] * 100:3.0f}% time, longest {max(rdur or [0]):.2f}s; ref moved {np.median(refmove or [0]):.1f} cmd {np.median(cmdmove or [0]):.1f} ticks; jump med/max {np.median(jump or [0]):.0f}/{max(jump or [0]):.0f}; breakaway |cmd-meas| med {np.median(np.abs(gap or [0])):.0f}; gravity bias {lag:.0f} ticks; peak |ref vel| {np.degrees(np.abs(vr).max()):.1f} deg/s med {np.degrees(np.median(np.abs(vr))):.1f}"
    )
print(
    "\ncommand oscillation: cmd path / ref path length",
    {
        a: round(float(np.abs(np.diff(cmd[:, c])).sum() / np.abs(np.diff(ref[:, c])).sum()), 1)
        for c, a in enumerate(names)
    },
    "meas/ref",
    {
        a: round(float(np.abs(np.diff(q[:, c])).sum() / np.abs(np.diff(ref[:, c])).sum()), 1)
        for c, a in enumerate(names)
    },
)
print(
    "direction flips cmd>3ticks/ref",
)
f = np.fft.rfftfreq(len(er), 0.02)
for c in range(5):
    A = np.abs(np.fft.rfft((er[:, c] - er[:, c].mean()) * np.hanning(len(er))))
    A[f < 0.1] = 0
    print(names[c], "dominant err freqs Hz", np.sort(f[np.argsort(A)[-4:]]).round(2))
dt = np.diff(t) * 1e3
print(
    "dt ms mean %.2f sd %.2f max %.1f" % (dt.mean(), dt.std(), dt.max()),
    "corr |jitter| with err",
    round(float(np.corrcoef(np.abs(dt - 20), n[1:])[0, 1]), 3),
)
i = n.argmax()
print("\naround max", t[i])
for m in range(i - 40, i + 16, 4):
    print(
        f"{t[m]:.2f} err {n[m]:4.1f} | meas-ref ticks {(er[m] / RAD).round(0)} | cmd-meas {((cmd[m] - q[m]) / RAD).round(0)}"
    )
