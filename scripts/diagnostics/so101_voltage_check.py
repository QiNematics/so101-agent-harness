#!/usr/bin/env python3
"""Run the stock LeRobot SO-101 teleoperation loop with voltage logging."""

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

from lerobot.scripts import lerobot_teleoperate as teleoperate


LEADER_PORT = os.environ["LEADER_PORT"]
FOLLOWER_PORT = os.environ["FOLLOWER_PORT"]
JOINTS = ("shoulder_lift", "elbow_flex")
PHASES = (
    (0, "baseline", "保持主臂不动，记录基线。"),
    (3, "lift_2", "只小幅抬一下 2 号肩关节，然后放回。"),
    (8, "rest", "主臂暂时保持不动。"),
    (10, "lift_3", "只小幅抬一下 3 号肘关节，然后放回。"),
    (15, "finish", "保持主臂不动，等待测试结束。"),
)
FIELDS = (
    "elapsed_s", "phase", "motor_id", "joint", "voltage_v",
    "position_deg", "requested_deg", "sent_goal_deg", "read_error",
)


def monitored_loop(original_loop, writer, log_file, *, robot, **kwargs):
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
            voltages = robot.bus.sync_read("Present_Voltage", JOINTS, normalize=False)
            read_error = ""
        except (ConnectionError, RuntimeError) as error:
            voltages = {}
            read_error = " ".join(str(error).split())

        for motor_id, joint in enumerate(JOINTS, start=2):
            position_key = f"{joint}.pos"
            raw_voltage = voltages.get(joint)
            writer.writerow({
                "elapsed_s": round(elapsed, 4),
                "phase": phase,
                "motor_id": motor_id,
                "joint": joint,
                "voltage_v": None if raw_voltage is None else raw_voltage / 10,
                "position_deg": observation.get(position_key),
                "requested_deg": action.get(position_key),
                "sent_goal_deg": sent.get(position_key),
                "read_error": read_error,
            })
        log_file.flush()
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
        raise SystemExit("Run this script without arguments for the 18-second voltage check.")
    log_dir = Path(__file__).resolve().parents[2] / "outputs" / "diagnostics"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"voltage-check-{datetime.now():%Y%m%d-%H%M%S-%f}.csv"
    original_loop = teleoperate.teleop_loop
    argv = sys.argv[:]

    with log_path.open("x", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=FIELDS)
        writer.writeheader()
        log_file.flush()
        print(f"Voltage log: {log_path}", flush=True)

        def loop(**kwargs):
            return monitored_loop(original_loop, writer, log_file, **kwargs)

        teleoperate.teleop_loop = loop
        sys.argv = [
            argv[0],
            "--robot.type=so101_follower",
            f"--robot.port={FOLLOWER_PORT}",
            "--robot.id=follower",
            "--robot.max_relative_target=3.0",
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
