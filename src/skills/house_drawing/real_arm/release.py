"""确认手臂在休息姿势后，关掉 1-5 号扭矩、把速度上限恢复为 0，并读回。不在休息姿势就什么都不做。"""

import sys, time
import numpy as np
from arm import RealArm, IDS, RAD
from geometry import Geometry, gripper_angle
from zero_fit import load_fit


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
