"""舵机加静摩擦的准静态模型（单位：刻度，力用 P=16 时的刻度表示），可一次算很多组参数。
F = g*(目标-位置) - 重力；卡住时 |F| > fs 才动；滑动时速度 = (F - fc*方向)/tau，力反向就停住。"""

import numpy as np
import os

LAT, CAP = (
    float(os.environ.get("LAT", 0)),
    float(os.environ.get("CAP", 1e9)),
)  # 实测：指令延迟 [s]；舵机内部目标的速度上限 [刻度/秒]
SUB, H = 10, 0.002  # 每拍 10 个小步，2 ms


class Servo:
    def __init__(s, q, fs, fc, tau, g, rng=None, jit=0.0, vmax=1e9, vmin=0.0):
        s.q = np.array(q, float)
        s.fs, s.fc, s.tau, s.g = (
            np.broadcast_to(np.asarray(a, float), s.q.shape) for a in (fs, fc, tau, g)
        )
        s.d = np.zeros(s.q.shape)
        s.rng, s.jit, s.vmax = rng, jit, vmax
        s.vmin = np.broadcast_to(np.asarray(vmin, float), s.q.shape)
        s.th = s.draw(np.ones(s.q.shape, bool), s.fs.copy())

    def draw(s, m, th):
        if s.rng is not None and s.jit:
            th = np.where(m, s.fs * np.exp(s.jit * s.rng.standard_normal(s.q.shape)), th)
            th = np.maximum(th, s.fc)
        return th

    old = goal = None

    def step(s, cmd, grav):
        n = round(LAT / H)
        if s.goal is None:
            s.old, s.goal = [cmd] * 4, np.broadcast_to(np.asarray(cmd, float), s.q.shape)
        s.old = [cmd, *s.old[:3]]
        for j in range(SUB):
            s.goal = s.goal + np.clip(s.old[max(0, -((j - n) // SUB))] - s.goal, -CAP * H, CAP * H)
            F = s.g * (s.goal - s.q) - grav
            start = (s.d == 0) & (np.abs(F) > s.th)
            d = np.where(start, np.sign(F), s.d)
            net = F * d - s.fc
            stop = (d != 0) & ~start & (net <= s.vmin * s.tau)
            s.d = np.where(stop, 0, d)
            s.q = s.q + np.where(s.d != 0, s.d * np.clip(net / s.tau, 0, s.vmax) * H, 0)
            if stop.any():
                s.th = s.draw(stop, s.th)
        return s.q
