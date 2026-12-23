"""发抖检测：1 秒内来回摆动的次数。静摩擦造成的单向跳动不会触发。"""

from collections import deque
import numpy as np
from arm import RAD
from so101_house.controller import SafetyStop


class ShakeStop(SafetyStop):
    pass


def swings(x, size):
    """x 里幅度至少为 size 的来回摆动次数（带回差，忽略小噪声）。"""
    n, direction, ext = 0, 0, x[0]
    for v in x[1:]:
        if direction >= 0 and v > ext or direction <= 0 and v < ext:
            if direction:
                ext = v
        if direction == 0:
            if abs(v - x[0]) >= size:
                direction, ext = (1 if v > x[0] else -1), v
        elif (ext - v) * direction >= size:
            n, direction, ext = n + 1, -direction, v
    return n


class ShakeDetector:
    def __init__(self, window=50, pos_ticks=4, amps=0.25, count=5):
        self.q, self.i = deque(maxlen=window), deque(maxlen=window)
        self.pos_ticks, self.amps, self.count = pos_ticks, amps, count

    def __call__(self, q, current):
        self.q.append(np.asarray(q) / RAD)
        self.i.append(current)
        if len(self.q) < 3:
            return
        Q, I = np.array(self.q), np.array(self.i)
        for k in range(5):
            a, b = swings(Q[:, k], self.pos_ticks), swings(I[:, k], self.amps)
            if a >= self.count or b >= self.count:
                raise ShakeStop(f"{k + 1} 号关节发抖：1 秒内位置摆动 {a} 次、电流摆动 {b} 次")
