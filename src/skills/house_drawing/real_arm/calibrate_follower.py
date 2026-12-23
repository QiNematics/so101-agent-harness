"""SO-101 从臂重新标定。用 LeRobot 自己的函数写舵机、存文件；全程扭矩关闭。中断或出错会自动写回旧标定。"""

import json, os, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
from paths import DATA, OLD_CAL, PICS, TOUCH_PYTHON, follower_port

HERE = Path(__file__).resolve().parent
BACKUP = (
    Path(sys.argv[1]).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else OLD_CAL
)  # 当前标定的备份文件夹
DEG = 360 / 4095
JOINTS = {
    "shoulder_pan": "底座：向左转到底，停 1 秒，再向右转到底，停 1 秒",
    "shoulder_lift": "大臂：向后仰到底，停 1 秒，再向前压到底，停 1 秒。向前压时把小臂折起来，别让夹爪碰桌面",
    "elbow_flex": "肘部：小臂向大臂折到底，停 1 秒，再完全伸开到底，停 1 秒",
    "wrist_flex": "手腕俯仰：夹爪向上抬到底，停 1 秒，再向下压到底，停 1 秒",
    "gripper": "夹爪：完全合拢，停 1 秒，再完全张开，停 1 秒",
}


class Abort(Exception):
    pass


def record(bus, joint, wait):
    """记录一个关节的两端。取连续 3 次读数的中位数，单次跳变不会算进去。"""
    lo, hi, last, n, stop, err = 9999, -1, [], 0, threading.Event(), []

    def poll():
        nonlocal lo, hi, n
        shown = 0
        try:
            while not stop.is_set():
                last.append(
                    int(
                        bus.sync_read("Present_Position", [joint], normalize=False, num_retry=5)[
                            joint
                        ]
                    )
                )
                del last[:-3]
                if len(last) == 3:
                    m = sorted(last)[1]
                    lo, hi, n = min(lo, m), max(hi, m), n + 1
                    if time.time() - shown > 0.2:
                        print(f"\r    已走过 {(hi - lo) * DEG:6.1f}°   ", end="", flush=True)
                        shown = time.time()
                time.sleep(0.01)
        except Exception as e:
            err.append(e)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    try:
        wait("")
    finally:
        stop.set()
        t.join(3)
    print()
    if err:
        raise err[0]
    if n < 5:
        raise Abort("没有读到位置")
    return lo, hi


def range_of(bus, joint, old_width, ask):
    """至少做两遍；连续两遍两端都相差不到 1.5° 才接受。"""
    prev = None
    for k in range(1, 9):
        ask(f"  第 {k} 遍，准备好后按回车开始：")
        print("    动完两端后按回车。")
        lo, hi = record(bus, joint, ask)
        if lo < 15 or hi > 4080 or hi - lo > 3300:
            raise Abort(f"{joint} 的读数越过了编码器边界，中间姿势离行程中间太远")
        if (hi - lo) * DEG < old_width - 4:
            print(
                f"    只有 {(hi - lo) * DEG:.1f}°，旧标定是 {old_width:.1f}°，有一端没推到底，再来一遍。"
            )
            prev = None
            continue
        if prev and abs(prev[0] - lo) * DEG < 1.5 and abs(prev[1] - hi) * DEG < 1.5:
            return min(prev[0], lo), max(prev[1], hi)
        if prev:
            print("    和上一遍相差超过 1.5°，再来一遍。")
        prev = (lo, hi)
    raise Abort(f"{joint} 多次都不一致")


def calibrate(bus, old, make, ask=input, sleep=time.sleep):
    """返回新标定。make(**字段) 生成 LeRobot 的 MotorCalibration。"""
    names = list(bus.motors)
    bus.disable_torque(num_retry=5)
    while True:
        ask("\n第 1 步：按回车后有 10 秒，双手把手臂摆成图上的中间姿势并保持不动：")
        for s in range(10, 0, -1):
            print(f"\r  {s:2d} ", end="", flush=True)
            sleep(1)
        a = np.array(
            [
                [
                    bus.sync_read("Present_Position", names, normalize=False, num_retry=5)[n]
                    for n in names
                ]
                for _ in range(9)
            ]
        )
        pos = dict(zip(names, np.median(a, axis=0)))
        off = {n: (pos[n] - (old[n]["range_min"] + old[n]["range_max"]) / 2) * DEG for n in names}
        far = [
            f"{n} {off[n]:+.0f}°"
            for n in names
            if n != "wrist_roll" and abs(off[n]) > (40 if n == "gripper" else 25)
        ]
        moved = np.ptp(np.sort(a, axis=0)[1:-1], axis=0).max() * DEG
        print("\r  按旧标定，各关节离中间：", {n: round(float(v)) for n, v in off.items()})
        if moved > 1.5:
            print("  读数时手臂在动，再来一次。")
            continue
        if far:
            print("  这些关节离中间太远，请对照图片重摆：", far)
            continue
        if (
            abs(off["wrist_roll"]) > 15
            and ask(
                f"  夹爪旋转和旧零位差 {off['wrist_roll']:+.0f}°。活动爪确实在正上方吗？是就输入 y，重摆直接回车："
            )
            .strip()
            .lower()
            != "y"
        ):
            continue
        break
    homing = bus.set_half_turn_homings()
    now = bus.sync_read("Present_Position", names, normalize=False, num_retry=5)
    if any(abs(now[n] - 2047) > 60 for n in names):
        raise Abort(f"零位没有写对：{now}")
    print(
        "  好了，可以慢慢放松，但仍要扶着手臂。\n\n第 2 步：一次只动一个关节，两端都要碰到硬限位；碰到就停，不要硬掰。"
    )
    lim = {"wrist_roll": (0, 4095)}
    for j, text in JOINTS.items():
        print(f"\n[{j}] {text}")
        lim[j] = range_of(bus, j, (old[j]["range_max"] - old[j]["range_min"]) * DEG, ask)
    new = {
        n: make(
            id=old[n]["id"],
            drive_mode=0,
            homing_offset=int(homing[n]),
            range_min=int(lim[n][0]),
            range_max=int(lim[n][1]),
        )
        for n in names
    }
    bus.write_calibration(new)
    if bus.read_calibration() != new:
        raise Abort("读回的标定和写入的不一致")
    return new


def compare(old, new):
    print(f"\n{'关节':16s}{'旧行程':>8s}{'新行程':>8s}{'零位移动':>10s}（度）")
    out = {}
    for n, c in new.items():
        o = old[n]
        mid = lambda d: (d["range_min"] + d["range_max"]) / 2 + d["homing_offset"]
        shift = ((mid(vars(c)) - mid(o) + 2048) % 4096 - 2048) * DEG
        out[n] = round(shift, 2)
        print(
            f"{n:16s}{(o['range_max'] - o['range_min']) * DEG:10.1f}{(c.range_max - c.range_min) * DEG:10.1f}{shift:+12.2f}"
        )
    return out


def main():
    from lerobot.motors import MotorCalibration
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    old = json.loads((BACKUP / "follower_old.json").read_text())
    robot = SO101Follower(SO101FollowerConfig(port=follower_port(), id="follower"))
    bus = robot.bus
    bus.connect()
    current = {n: vars(c) for n, c in bus.read_calibration().items()}
    if current != old:
        bus.disconnect(False)
        sys.exit(
            "舵机里的标定和备份不一样，没有动。请先运行 backup_calibration.py 做一份新备份，再把备份文件夹作为参数。"
        )
    if hasattr(os, "startfile"):
        os.startfile(PICS / "middle_pose.png")
    else:
        print("中间姿势见图片：", PICS / "middle_pose.png")
    print(
        "扭矩全程关闭，手臂不会自己动，也不会自己撑住，请一直用手扶着。随时按 Ctrl+C 退出，旧标定会自动写回。"
    )
    try:
        new = calibrate(bus, old, MotorCalibration)
        for n in bus.motors:
            bus.write("Lock", n, 1)
        robot.calibration = new
        robot._save_calibration()
        out = DATA / f"calibration_new_{time.strftime('%Y-%m-%d_%H%M')}"
        out.mkdir()
        (out / "follower.json").write_text(robot.calibration_fpath.read_text())
        (out / "zero_shift_deg.json").write_text(json.dumps(compare(old, new), indent=1))
        bus.disconnect(False)
    except BaseException as e:
        print(f"\n没有完成：{e!r}\n正在写回旧标定……")
        try:
            bus.disconnect(False)
        except BaseException:
            pass
        if robot.calibration_fpath.exists():
            robot.calibration_fpath.unlink()
        sys.exit(
            subprocess.run(
                [sys.executable, str(HERE / "restore_calibration.py"), str(BACKUP)]
            ).returncode
            or 1
        )
    print("\n新标定已写入舵机，并保存到：", out)
    if TOUCH_PYTHON.exists():
        subprocess.run([str(TOUCH_PYTHON), str(HERE / "touch_check.py"), str(out)])
    else:
        print("请用装了 mujoco 的 Python 运行：touch_check.py", out)


if __name__ == "__main__":
    main()
