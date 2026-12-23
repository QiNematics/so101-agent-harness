"""真机接口：5 个手臂关节的 read()/write()，单位弧度，零位与仿真模型相同。

标定直接取自舵机（LeRobot 写在里面的 Min/Max_Position_Limit），只读，不修改。
会临时写入的寄存器都在 RAM 里：扭矩开关、目标位置、速度上限；release() 时恢复。
夹爪（6 号）完全不碰。
"""

import json, sys, time
from pathlib import Path
import numpy as np
import scservo_sdk as scs

from paths import NEW_CAL, follower_port
from so101_house.controller import SafetyStop

RAD = 2 * np.pi / 4095  # 与 LeRobot 的换算一致
IDS = [1, 2, 3, 4, 5]


class RealArm:
    def __init__(self, port=None, dt=0.02, speed_cap=0.8, max_step=0.02, offset=None):
        port = port or follower_port()
        self.dt, self.max_step = dt, max_step
        self.cap_ticks = int(speed_cap / RAD)
        self.port, self.ph = scs.PortHandler(port), scs.PacketHandler(0)
        if not (self.port.openPort() and self.port.setBaudRate(1_000_000)):
            raise RuntimeError(f"打不开 {port}")
        self.sr = scs.GroupSyncRead(
            self.port, self.ph, 56, 15
        )  # 56..70：位置、速度、负载、电压、温度、状态、电流
        for i in IDS:
            self.sr.addParam(i)
        self.sw = scs.GroupSyncWrite(self.port, self.ph, 42, 2)
        for i in range(1, 7):
            if self._r2(i, 3) != 777 or self._r1(i, 33) != 0:
                raise RuntimeError(f"{i} 号舵机型号或模式不对")
        lim = np.array([[self._r2(i, 9), self._r2(i, 11)] for i in range(1, 7)], float)
        self.raw_limits, self.mid = lim[:5], lim[:5].mean(axis=1)
        if offset is not None:  # 零位修正只在软件里，不写舵机
            old = json.loads((NEW_CAL / "follower.json").read_text())
            if [
                [c["range_min"], c["range_max"], c["homing_offset"] % 4096] for c in old.values()
            ] != [
                [int(a), int(b), (-(h & 0x7FF) if h & 0x800 else h) % 4096]
                for (a, b), h in zip(lim, [self._r2(i, 31) for i in range(1, 7)])
            ]:
                raise RuntimeError("舵机里的标定不是零位修正所对应的那一份")
            self.mid = self.mid - np.asarray(offset) / RAD
        self.grip_limits = lim[5]
        self.limits = (self.raw_limits - self.mid[:, None]) * RAD
        self.enabled, self.last_target, self.next_tick = False, None, None
        self.bad, self.overruns, self.peak_current = np.zeros((5, 3), int), 0, np.zeros(5)
        self.current = np.zeros(5)
        self.saved_speed = {i: self._r2(i, 46) for i in IDS}

    def _retry(self, f, *a):
        for _ in range(8):
            v, r, _e = f(self.port, *a)
            if r == 0:
                return v
        raise RuntimeError(f"读寄存器失败 {a}")

    def _r1(self, i, a):
        return self._retry(self.ph.read1ByteTxRx, i, a)

    def _r2(self, i, a):
        return self._retry(self.ph.read2ByteTxRx, i, a)

    def _w(self, i, a, v, n):
        f = self.ph.write1ByteTxRx if n == 1 else self.ph.write2ByteTxRx
        rd = self._r1 if n == 1 else self._r2
        for _ in range(8):
            f(self.port, i, a, int(v))
            if rd(i, a) == int(v):
                return
        raise RuntimeError(f"写 {i} 号寄存器 {a} 失败")

    def gains(self):
        """每个舵机的 [P, I, D, 锁定标志]。锁定为 1 时，按 Feetech 手册，增益的改动断电后不保留。"""
        return {
            i: [self._r1(i, 21), self._r1(i, 23), self._r1(i, 22), self._r1(i, 55)] for i in IDS
        }

    def set_p(self, values):
        """逐个写 P 并读回；某一个失败也继续写其余的，最后再报错。"""
        failed = []
        for i, v in values.items():
            try:
                self._w(i, 21, v, 1)
            except RuntimeError:
                failed.append(i)
        if self.next_tick is not None:
            self.next_tick = time.perf_counter()
        if failed:
            raise RuntimeError(f"{failed} 号的 P 没有写成功")

    def torque_flags(self):
        return [self._r1(i, 40) for i in range(1, 7)]

    def gripper_ticks(self):
        return self._r2(6, 56)

    def read(self):
        """5 个关节角；通信失败返回 NaN，由 ReadingFilter 处理。"""
        if self.sr.txRxPacket() != 0:
            return np.full(5, np.nan)
        q, health = np.empty(5), np.empty((5, 3))
        for k, i in enumerate(IDS):
            if not self.sr.isAvailable(i, 56, 15):
                return np.full(5, np.nan)
            q[k] = (self.sr.getData(i, 56, 2) - self.mid[k]) * RAD
            cur = self.sr.getData(i, 69, 2) & 0x7FFF
            health[k] = self.sr.getData(i, 62, 1) / 10, self.sr.getData(i, 63, 1), cur * 6.5e-3
        self.peak_current = np.maximum(self.peak_current, health[:, 2])
        self.current = health[:, 2].copy()
        if self.enabled:  # 单次跳变不算，连续 10 次（0.2 s）异常才停
            is_bad = np.column_stack([health[:, 0] < 4.4, health[:, 1] > 60, health[:, 2] > 1.5])
            self.bad = np.where(is_bad, self.bad + 1, 0)
            if self.bad.max() >= 10:
                k, w = np.argwhere(self.bad >= 10)[0]
                raise SafetyStop(
                    f"{IDS[k]} 号舵机持续异常：{['电压低', '温度高', '电流大'][w]} {health[k].round(2)}"
                )
        return q

    def _send(self, q):
        ticks = np.clip(
            np.rint(np.asarray(q) / RAD + self.mid), self.raw_limits[:, 0], self.raw_limits[:, 1]
        ).astype(int)
        self.sw.clearParam()
        for i, t in zip(IDS, ticks):
            self.sw.addParam(i, [scs.SCS_LOBYTE(int(t)), scs.SCS_HIBYTE(int(t))])
        if self.sw.txPacket() != 0:
            raise SafetyStop("发送目标位置失败")

    def _median(self):
        q = np.nanmedian([self.read() for _ in range(9)], axis=0)
        if not np.all(np.isfinite(q)):
            raise SafetyStop("读不到关节位置")
        return q

    def enable(self):
        """先把目标设成当前位置，再开扭矩，所以手臂不会跳。"""
        q = self._median()
        for i in IDS:
            self._w(i, 46, self.cap_ticks, 2)
        self._send(q)
        for k, i in enumerate(IDS):
            goal = self._r2(i, 42)
            if abs(goal - (q[k] / RAD + self.mid[k])) > 3:
                raise SafetyStop(f"{i} 号目标位置没有写进去，未开扭矩")
        self.last_target, self.enabled = q, True
        for i in IDS:
            self._w(i, 40, 1, 1)
        self.next_tick = time.perf_counter()
        return q

    def write(self, q):
        """发送目标并等到下一拍。拒绝任何突跳的目标。"""
        q = np.asarray(q, float)
        if not self.enabled:
            raise RuntimeError("扭矩没开")
        if not np.all(np.isfinite(q)) or np.max(np.abs(q - self.last_target)) > self.max_step:
            raise SafetyStop("目标位置突跳，已拒绝")
        self._send(q)
        self.last_target = q.copy()
        self.next_tick += self.dt
        now = time.perf_counter()
        if now > self.next_tick:
            self.overruns += 1
            self.next_tick = now
        while (left := self.next_tick - time.perf_counter()) > 0:
            time.sleep(left - 0.002 if left > 0.004 else 0)

    def hold(self):
        """出问题时停住，扭矩保持。目标离实际位置太远（可能顶住了）才改成当前位置。"""
        self.bad[:] = 0
        qs = np.array([self.read() for _ in range(9)])
        if np.isfinite(qs).all(1).sum() >= 3:
            q = np.nanmedian(qs, axis=0)
            if np.max(np.abs(q - self.last_target)) > 0.12:
                self._send(q)
                self.last_target = q

    def release(self):
        """只在手臂已经撑稳时调用：关扭矩，恢复速度寄存器。"""
        for i in IDS:
            self._w(i, 40, 0, 1)
        self.enabled = False
        for i in IDS:
            self._w(i, 46, self.saved_speed[i], 2)

    def close(self):
        self.port.closePort()
