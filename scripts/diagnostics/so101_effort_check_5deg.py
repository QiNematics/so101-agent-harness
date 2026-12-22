#!/usr/bin/env python3
"""Run the stock LeRobot SO-101 teleoperation loop with effort logging."""

import csv
import os
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from lerobot.scripts import lerobot_teleoperate as teleoperate


LEADER_PORT = os.environ["LEADER_PORT"]
FOLLOWER_PORT = os.environ["FOLLOWER_PORT"]
JOINTS = ("shoulder_lift", "elbow_flex")
CAPS = {
    "shoulder_pan": 3.0, "shoulder_lift": 5.0, "elbow_flex": 5.0,
    "wrist_flex": 3.0, "wrist_roll": 3.0, "gripper": 3.0,
}
PHASES = (
    (0, "baseline", "保持主臂不动，记录基线。"),
    (3, "lift_2", "只缓慢小幅抬一下 2 号肩关节，随即放回，抬不动别硬顶。"),
    (8, "rest", "主臂暂时保持不动。"),
    (10, "lift_3", "只缓慢小幅抬一下 3 号肘关节，随即放回，抬不动别硬顶。"),
    (15, "finish", "保持主臂不动，等待测试结束。"),
)
FIELDS = (
    "elapsed_s", "phase", "motor_id", "joint", "voltage_v",
    "cap_deg", "position_deg", "requested_deg", "sent_goal_deg",
    "current_raw", "current_abs_ma", "load_raw", "drive_signed_pct",
    "torque_enable", "torque_limit_raw", "goal_ticks", "position_ticks",
    "temperature_c", "status", "packet_status", "read_error",
)


def signed_magnitude(word, bit):
    magnitude = word & ((1 << bit) - 1)
    return -magnitude if word & (1 << bit) else magnitude


def decode(data, packet_status):
    """STS3215 SRAM, addresses 40 to 70 inclusive. Retain raw feedback."""
    if len(data) != 31:
        raise ValueError(f"short telemetry frame ({len(data)} bytes)")

    def word(address):
        return int.from_bytes(data[address - 40:address - 38], "little")

    current, load = word(69), word(60)
    return {
        "current_raw": current,
        "current_abs_ma": (current & 0x7fff) * 6.5,
        "load_raw": load,
        "drive_signed_pct": signed_magnitude(load, 10) / 10,
        "voltage_v": data[62 - 40] / 10,
        "temperature_c": data[63 - 40],
        "status": data[65 - 40],
        "packet_status": packet_status,
        "torque_enable": data[0],
        "torque_limit_raw": word(48),
        "goal_ticks": signed_magnitude(word(42), 15),
        "position_ticks": signed_magnitude(word(56), 15),
    }


def monitored_loop(original_loop, writer, log_file, *, robot, **kwargs):
    if robot.config.max_relative_target != CAPS:
        raise RuntimeError("遥操作限幅与预期不符，停止测试。")
    get_observation = robot.get_observation
    send_action = robot.send_action
    started = time.monotonic()
    observation = {}
    previous_phase = None

    def observe():
        nonlocal observation
        observation = get_observation()
        return observation

    def send_and_sample(action):
        nonlocal previous_phase
        sent = send_action(action)
        elapsed = time.monotonic() - started
        _, phase, prompt = next(item for item in reversed(PHASES) if elapsed >= item[0])
        if phase != previous_phase:
            print(f"\n{prompt}", file=sys.stderr, flush=True)
            previous_phase = phase

        try:
            # Reuse the official loop's open bus. No extra commands to move the arm.
            frames = robot.bus._connected_bus.sync_read_raw_with_error([2, 3], 40, 31)
            samples = {i: decode(*f) for i, f in zip((2, 3), frames, strict=True)}
            read_error = ""
        except (OSError, RuntimeError, ValueError, TimeoutError) as error:
            samples = {}
            read_error = " ".join(str(error).split()) or type(error).__name__
            print(f"采样失败 {read_error}", file=sys.stderr, flush=True)

        for motor_id, joint in enumerate(JOINTS, start=2):
            position_key = f"{joint}.pos"
            writer.writerow({
                "elapsed_s": round(elapsed, 4),
                "phase": phase,
                "motor_id": motor_id,
                "joint": joint,
                **samples.get(motor_id, {}),
                "cap_deg": CAPS[joint],
                "position_deg": observation.get(position_key),
                "requested_deg": action.get(position_key),
                "sent_goal_deg": sent.get(position_key),
                "read_error": read_error,
            })
        log_file.flush()
        if samples and int(elapsed * 15) % 5 == 0:
            line = "   ".join(
                f"{i}号 {s['current_abs_ma']:.0f} mA  驱动 {s['drive_signed_pct']:+.1f}%"
                for i, s in samples.items()
            )
            print(f"\n{elapsed:4.1f}s  {line}   {prompt}", file=sys.stderr, flush=True)
        return sent

    robot.get_observation = observe
    robot.send_action = send_and_sample
    try:
        return original_loop(robot=robot, **kwargs)
    finally:
        robot.get_observation = get_observation
        robot.send_action = send_action


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Run this script without arguments for the 18-second effort check.")
    print("即将启动 18 秒遥操作。2、3 号限幅 5°，其余维持 3 个单位。")
    if input("确认两臂姿态已对齐、空载、从臂周围已清空。输入 GO 开始，其他输入退出。 ").strip() != "GO":
        return
    log_dir = Path(__file__).resolve().parents[2] / "outputs" / "diagnostics"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"effort-check-5deg-{datetime.now():%Y%m%d-%H%M%S-%f}.csv"
    original_loop = teleoperate.teleop_loop
    argv = sys.argv[:]

    with log_path.open("x", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=FIELDS)
        writer.writeheader()
        log_file.flush()
        print(f"Effort log: {log_path}", flush=True)

        def loop(**kwargs):
            return monitored_loop(original_loop, writer, log_file, **kwargs)

        teleoperate.teleop_loop = loop
        sys.argv = [
            argv[0],
            "--robot.type=so101_follower",
            f"--robot.port={FOLLOWER_PORT}",
            "--robot.id=follower",
            "--robot.max_relative_target=" + json.dumps(CAPS),
            "--teleop.type=so101_leader",
            f"--teleop.port={LEADER_PORT}",
            "--teleop.id=leader",
            "--fps=15",
            "--teleop_time_s=18",
        ]
        try:
            teleoperate.main()
        finally:
            teleoperate.teleop_loop = original_loop
            sys.argv = argv


if __name__ == "__main__":
    main()
