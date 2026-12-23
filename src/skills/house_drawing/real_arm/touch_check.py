"""第 3 步：点桌面 7 个位置，检查标定。扭矩关闭，只读舵机；不改标定，也不修正结果。
用法：python touch_check.py [标定文件夹]，不填就用最新的 calibration_new_*。每点一个就保存一次，重跑不会覆盖以前的记录。"""

import json, sys, time, traceback
from pathlib import Path
import numpy as np
import scservo_sdk as scs
from arm import RealArm
from geometry import Geometry, gripper_angle
from paths import DATA, follower_port

TABLE = -2.4  # mm，模型里底座底面的高度；底座没有垫高
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
POINTS = [
    "正前方近处（离底座前沿约 12 cm）",
    "正前方中间（约 18 cm）",
    "正前方远处（约 25 cm）",
    "左前方近处",
    "左前方远处",
    "右前方近处",
    "右前方远处",
]


def powered(port=None):
    """哪些舵机有应答。"""
    p, h = scs.PortHandler(port or follower_port()), scs.PacketHandler(0)
    try:
        if not p.openPort() or not p.setBaudRate(1_000_000):
            return None
        return [i for i in range(1, 7) if any(h.ping(p, i)[1] == 0 for _ in range(5))]
    except Exception:
        return None
    finally:
        if p.is_open:
            p.closePort()


def same_calibration(a, cal):
    off = lambda o: -(o & 0x7FF) if o & 0x800 else o
    return all(
        (off(a._r2(c["id"], 31)), a._r2(c["id"], 9), a._r2(c["id"], 11))
        == (c["homing_offset"], c["range_min"], c["range_max"])
        for c in cal.values()
    )


def touch(a, g, name, ask):
    while True:
        ask(f"  {name}：")
        q = np.array([a.read() for _ in range(15)])
        q = q[np.isfinite(q).all(1)]
        if len(q) < 9:
            raise RuntimeError("舵机没有应答")
        if np.ptp(np.sort(q, axis=0)[1:-1], axis=0).max() < 0.01:
            break
        print("    手臂在动，请保持不动，再按一次回车。")
    q = np.median(q, axis=0)
    grip = gripper_angle(a.gripper_ticks(), a.grip_limits, g.m)
    p = g.lowest(q, grip, only=("gripper", "moving_jaw_so101_v1")) * 1000
    print(f"    已保存。算出的高度比桌面 {p[2] - TABLE:+.1f} mm")
    return dict(name=name, q=q.tolist(), grip=float(grip), tip_mm=p.tolist())


def check(a, g, cal, fpath, ask=input):
    if any(a.torque_flags()):
        raise RuntimeError("有舵机扭矩开着")
    if not same_calibration(a, cal):
        raise RuntimeError("舵机里的标定和新文件不一致")
    print(
        "舵机里的标定和新文件一致，扭矩是关的。\n\n夹爪合拢、朝下，用指尖轻点桌面。每点好一个位置，保持不动，按回车。偏差大也没关系，照实点就行。"
    )
    T = []
    for name in POINTS:
        T.append(touch(a, g, name, ask))
        fpath.write_text(json.dumps(T, ensure_ascii=False, indent=1), encoding="utf-8")
    e = np.array([t["tip_mm"][2] - TABLE for t in T])
    print(f"\n不做任何修正：平均偏差 {e.mean():+.1f} mm，最高和最低相差 {np.ptp(e):.1f} mm")
    return T


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(DATA.glob("calibration_new_*"))[-1]
    ids = powered()
    if ids is None:
        sys.exit("打不开串口：USB 线没插好，或有别的程序占用。")
    if len(ids) < 6:
        sys.exit(
            f"有应答的舵机：{ids or '一个都没有'}。请检查手臂电源和舵机线，再重新运行这条命令。标定不受影响。"
        )
    fpath = out / f"touch_check_{time.strftime('%H%M%S')}.json"
    a = None
    try:
        a = RealArm()
        check(a, Geometry(0.0), json.loads((out / "follower.json").read_text()), fpath)
        print("全部完成。请把手臂放回能自己撑稳的姿势。")
    except BaseException as e:
        fpath.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"\n没有完成：{e!r}\n已点的位置都保存了，标定没有被改动。原因见 .error.txt。")
        sys.exit(1)
    finally:
        if a:
            a.close()


if __name__ == "__main__":
    main()
