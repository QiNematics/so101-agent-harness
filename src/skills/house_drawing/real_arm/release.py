"""确认手臂在休息姿势后，关掉 1-5 号扭矩、把速度上限恢复为 0，并读回。不在休息姿势就什么都不做。"""

import sys, time
import numpy as np
from arm import RealArm, IDS, RAD
from geometry import Geometry, gripper_angle
from zero_fit import load_fit

# 这只手臂不通电也能自己撑住的姿势（1-5 号刻度，2026-12-23 多次关扭矩都没有下沉）。换了标定或桌面就要重新确认。
REST, REST_TOL = np.array([2033, 2399, 1896, 2847, 2046]), 12


def auto_release(a, err):
    """正常结束、P 已恢复、五个关节都回到 REST 附近（约 1°）时关扭矩；否则什么都不做，扭矩保持。返回是否关了。"""
    why = None
    if err is not None:
        why = "没有正常结束"
    elif {g[0] for g in a.gains().values()} != {16}:
        why = "P 没有恢复为 16"
    else:
        d = np.abs(a._median() / RAD + a.mid - REST)
        if not np.all(d <= REST_TOL):
            why = f"不在已确认的休息姿势，和它差 {d.round().astype(int).tolist()} 刻度"
    if why:
        print(f"扭矩保持开着：{why}。确认手臂撑稳或有人扶着，再运行 release.py。")
        return False
    a.saved_speed = {i: 0 for i in IDS}
    a.release()
    time.sleep(0.5)
    off, still = (
        not any(a.torque_flags()[:5]),
        np.abs(a._median() / RAD + a.mid - REST).max() <= REST_TOL + 5,
    )
    print(
        "已回到休息姿势，扭矩已关并读回。"
        if off and still
        else f"请检查手臂：扭矩 {a.torque_flags()}，关闭后{'没有' if still else '有'}移动"
    )
    return off


def main():
    f = load_fit()
    g = Geometry(0.0)
    a = RealArm(offset=f["offset"])
    q = a._median()
    gap = (
        g.lowest(q, gripper_angle(a.gripper_ticks(), a.grip_limits, g.m))[2] - f["table_z"]
    ) * 1000
    print(
        "刻度",
        (q / RAD + a.mid).round(),
        " 指尖离桌面 mm：",
        round(gap, 1),
        " 扭矩：",
        a.torque_flags(),
    )
    if abs(gap) > 8:
        a.close()
        sys.exit("指尖没有撑在桌面上，扭矩保持不变。")
    a.saved_speed = {i: 0 for i in IDS}
    a.release()
    time.sleep(1)
    print(
        "扭矩：",
        a.torque_flags(),
        " 速度上限：",
        [a._r2(i, 46) for i in IDS],
        " P：",
        [g[0] for g in a.gains().values()],
        " 下沉刻度：",
        ((a._median() - q) / RAD).round(),
    )
    a.close()
    print("串口已关闭")


if __name__ == "__main__":
    main()
