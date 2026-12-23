"""比较主臂和从臂的标定。只读：不写舵机，不改扭矩，机械臂不会自己动。

    python compare_arms.py files <旧校准文件夹>   只比较校准文件，不连接机械臂
    python compare_arms.py check                 连接两台臂，只核对校准和扭矩
    python compare_arms.py arms                  连接两台臂，比较同一姿势下的读数
"""

import argparse
import json
import os
import time
from pathlib import Path
from statistics import median

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
NAMES = {
    "shoulder_pan": "底座旋转",
    "shoulder_lift": "肩部",
    "elbow_flex": "肘部",
    "wrist_flex": "手腕俯仰",
    "wrist_roll": "手腕旋转",
    "gripper": "夹爪",
}
DEG = 360 / 4095
LIMIT = 5.0  # 平均差超过这个值（度，夹爪为 %）才算明显
SPREAD = 5.0  # 各姿势之间的差别超过这个值，说明姿势没有摆一致
POSES = [
    "两台臂都放在休息姿势，夹爪完全合上",
    "两台臂都抬到中间高度，前臂水平，夹爪朝前并保持水平，夹爪完全张开",
    "两台臂的底座都向左转约 45°，前臂抬高，夹爪朝下，夹爪完全合上",
]


def load(folder: Path, kind: str, arm_id: str) -> dict[str, MotorCalibration]:
    path = folder / kind / f"{arm_id}.json"
    return {name: MotorCalibration(**values) for name, values in json.loads(path.read_text()).items()}


def follower_dir(folder: Path) -> str:
    """旧版本的 LeRobot 用 so101_follower，0.7.1 用 so_follower。"""
    arm_id = os.environ["FOLLOWER_ID"]
    for kind in ("robots/so_follower", "robots/so101_follower"):
        if (folder / kind / f"{arm_id}.json").is_file():
            return kind
    raise SystemExit(f"在 {folder} 里找不到从臂的校准文件 {arm_id}.json")


def zero(cal: MotorCalibration) -> float:
    """读数为 0 时编码器的实际位置。飞特舵机：读数 = 实际位置 - homing_offset。"""
    return (cal.range_min + cal.range_max) / 2 + cal.homing_offset


def wrap(ticks: float) -> float:
    return (ticks + 2048) % 4096 - 2048


def compare_files(old_folder: Path) -> None:
    new = load(HF_LEROBOT_CALIBRATION, "robots/so_follower", os.environ["FOLLOWER_ID"])
    old = load(old_folder, follower_dir(old_folder), os.environ["FOLLOWER_ID"])
    leader = load(HF_LEROBOT_CALIBRATION, "teleoperators/so_leader", os.environ["LEADER_ID"])

    print("零点变化：从臂新旧校准之间，读数为 0 的位置移动了多少度。")
    print("行程：标定时记录到的活动范围，单位是度。\n")
    print(f"{'关节':<16}{'零点变化':>10}{'旧从臂行程':>12}{'新从臂行程':>12}{'主臂行程':>12}")
    for name in JOINTS:
        spans = [(c[name].range_max - c[name].range_min) * DEG for c in (old, new, leader)]
        shift = wrap(zero(new[name]) - zero(old[name])) * DEG
        print(f"{name:<16}{shift:>+10.1f}{spans[0]:>14.1f}{spans[1]:>16.1f}{spans[2]:>15.1f}   {NAMES[name]}")


def make_bus(port: str, calibration: dict[str, MotorCalibration]) -> SerialMotorsBus:
    motors = {
        name: Motor(i, "sts3215", MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES)
        for i, name in enumerate(JOINTS, start=1)
    }
    return SerialMotorsBus(port=port, motors=motors, calibration=calibration)


def check(label: str, bus: SerialMotorsBus) -> bool:
    """校准文件和舵机一致，并且扭矩是关的，才返回 True。"""
    ok = True
    stored = bus.read_calibration()
    for name in JOINTS:
        a, b = bus.calibration[name], stored[name]
        want = (a.homing_offset, a.range_min, a.range_max)
        have = (b.homing_offset, b.range_min, b.range_max)
        if want != have:
            ok = False
            print(f"  {label} {name}: 文件 {want}，舵机 {have}")
    print(f"{label}：校准文件和舵机{'一致' if ok else '不一致'}")

    torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=3)
    on = [name for name, value in torque.items() if value]
    if on:
        ok = False
        print(f"{label}：这些关节的扭矩开着：{', '.join(on)}。程序不会去关，请先告诉 Claude。")
    else:
        print(f"{label}：扭矩都是关的")
    return ok


def read(bus: SerialMotorsBus, samples: int = 25) -> dict[str, float]:
    """取中位数，单次误读不会影响结果。"""
    rows = []
    for _ in range(samples):
        rows.append(bus.sync_read("Present_Position", num_retry=3))
        time.sleep(0.02)
    return {name: median(row[name] for row in rows) for name in JOINTS}


def difference(name: str, leader: float, follower: float) -> float:
    diff = follower - leader
    return (diff + 180) % 360 - 180 if name == "wrist_roll" else diff


def verdict(diffs: list[float]) -> str:
    mean = sum(diffs) / len(diffs)
    if max(diffs) - min(diffs) > SPREAD:
        return "姿势没有摆一致，请重测"
    return "差得明显" if abs(mean) > LIMIT else "可以"


def make_buses() -> tuple[SerialMotorsBus, SerialMotorsBus]:
    follower_cal = load(HF_LEROBOT_CALIBRATION, "robots/so_follower", os.environ["FOLLOWER_ID"])
    leader_cal = load(HF_LEROBOT_CALIBRATION, "teleoperators/so_leader", os.environ["LEADER_ID"])
    leader = make_bus(os.environ["LEADER_PORT"], leader_cal)
    follower = make_bus(os.environ["FOLLOWER_PORT"], follower_cal)
    return leader, follower


def check_arms() -> None:
    """一台臂没接好时，仍然检查另一台。"""
    for label, bus in zip(("主臂", "从臂"), make_buses(), strict=True):
        try:
            bus.connect()
            check(label, bus)
        except (ConnectionError, RuntimeError) as error:
            print(f"{label}：没有连上。检查 USB 和电源。{error}")
        finally:
            bus.disconnect(disable_torque=False)


def compare_arms(wait_s: int) -> None:
    leader, follower = make_buses()
    try:
        leader.connect()
        follower.connect()
        leader_ok = check("主臂", leader)
        follower_ok = check("从臂", follower)
        if not (leader_ok and follower_ok):
            print("\n先停在这里，没有做比较。请把上面的内容发给 Claude。")
            return

        print(f"\n用手摆姿势。按回车后有 {wait_s} 秒把两台臂扶稳，然后自动读数。")
        diffs: dict[str, list[float]] = {name: [] for name in JOINTS}
        for i, pose in enumerate(POSES, start=1):
            input(f"\n姿势 {i}/{len(POSES)}：{pose}。准备好后按回车……")
            time.sleep(wait_s)
            a, b = read(leader), read(follower)
            print("读数完成。先把两台臂慢慢放回休息姿势，再松手。")
            for name in JOINTS:
                diffs[name].append(difference(name, a[name], b[name]))

        print("\n从臂读数减主臂读数。夹爪的单位是 %，其他关节是度。\n")
        print(f"{'关节':<16}" + "".join(f"{f'姿势{i}':>8}" for i in range(1, len(POSES) + 1)) + f"{'平均':>8}  结论")
        for name in JOINTS:
            values = diffs[name]
            cells = "".join(f"{v:>+10.1f}" for v in values)
            print(f"{name:<16}{cells}{sum(values) / len(values):>+10.1f}  {verdict(values)}（{NAMES[name]}）")
    finally:
        # disable_torque=False：断开时也不写舵机
        for bus in (leader, follower):
            bus.disconnect(disable_torque=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="比较主臂和从臂的标定（只读）")
    sub = parser.add_subparsers(dest="mode", required=True)
    files = sub.add_parser("files", help="只比较校准文件，不连接机械臂")
    files.add_argument("old_folder", type=Path, help="旧校准的备份文件夹")
    sub.add_parser("check", help="连接两台臂，只核对校准和扭矩")
    arms = sub.add_parser("arms", help="连接两台臂，比较读数")
    arms.add_argument("--wait", type=int, default=8, help="按回车后等几秒再读数")
    args = parser.parse_args()
    if args.mode == "files":
        compare_files(args.old_folder.expanduser())
    elif args.mode == "check":
        check_arms()
    else:
        compare_arms(args.wait)


if __name__ == "__main__":
    main()
