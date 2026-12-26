"""从头到尾跑 run_agent.sh：模拟的手臂，真机录像里的画面。每个约 1 分钟，所以单独运行：

scripts/test_without_hardware.sh -p "sim_run*.py"
"""

import json
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class Run:
    def __init__(self, *args, **env):
        self.folder = Path(tempfile.mkdtemp())
        (self.folder / "env.sh").write_text(
            "export FOLLOWER_PORT=/dev/simulated-arm FOLLOWER_ID=follower\n"
            "export WRIST_CAM=/dev/fake-wrist-video-index0 FRONT_CAM=/dev/fake-front-video-index0\n"
        )
        env = os.environ | {
            "ARM_ENV": str(self.folder / "env.sh"), "EVENTS": str(self.folder / "events"),
            "ENTRY": str(Path(__file__).with_name("sim_entry.py")), "OMP_NUM_THREADS": "2",
        } | env  # fmt: skip
        env.pop("DISPLAY", None)
        self.process = subprocess.Popen(
            ["bash", str(ROOT / "scripts/run_agent.sh"), *args, "--output", str(self.folder / "runs")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
        )  # fmt: skip
        self.text, self.seen = "", 0
        threading.Thread(target=self._collect, daemon=True).start()

    def _collect(self):
        for line in self.process.stdout:
            self.text += line

    def wait(self, pattern, seconds=120):
        end = time.time() + seconds
        while time.time() < end:
            if found := re.search(pattern, self.text[self.seen :]):
                self.seen += found.end()
                time.sleep(0.3)
                return
            if self.process.poll() is not None:
                time.sleep(0.3)
                if not re.search(pattern, self.text[self.seen :]):
                    break
            time.sleep(0.02)
        raise AssertionError(f"没有等到“{pattern}”：\n{self.text[-3000:]}")

    def type(self, line=""):
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def begin(self):
        self.wait("运行时按 (Enter|Ctrl)")
        assert not self.events, self.events  # 确认之前没有碰过手臂
        self.type()

    def end(self):
        return self.process.wait(60)

    @property
    def events(self):
        file = self.folder / "events"
        return [x.split(" ", 1)[1] for x in file.read_text().splitlines()] if file.exists() else []

    @property
    def goals(self):
        return np.array([[float(v) for v in e.split()[1:]] for e in self.events if e.startswith("GOAL")])

    @property
    def log(self):
        file = next((self.folder / "runs").glob("*/log.jsonl"))
        return [json.loads(x) for x in file.read_text().splitlines()]


class WholeRun(unittest.TestCase):
    def test_three_balls_with_one_miss(self):
        r = Run(PLAN="ok miss ok ok")
        r.begin()
        self.assertEqual(r.wait("三个球都收好了", 300), None)
        self.assertEqual(r.end(), 0, r.text)
        self.assertEqual(
            [e for e in r.events if e.startswith("PICK")],
            ["PICK pink ok", "PICK blue miss", "PICK blue ok", "PICK green ok"],
        )
        picks = [(x["status"], x["reason"]) for x in r.log if x.get("tool") == "pick_and_place"]
        self.assertEqual(picks, [("ok", None), ("failed", "not_grasped"), ("ok", None), ("ok", None)])
        self.assertEqual([x["ball"] for x in r.log if x.get("check") == "grasped?"], [True, False, True, True])
        self.assertEqual(r.events[-2:], ["TORQUE off", "PORT closed"])
        self.assertIn("已经松力", r.log[-1]["release"])
        self.assertLess(np.abs(r.goals[-1][:5] - r.goals[0][:5]).max(), 1.5)  # 松力时在起始姿势
        self.assertLessEqual(np.abs(np.diff(r.goals[:, :5], axis=0)).max(), 15.01)

    def test_step_by_step(self):
        r = Run("粉", "--step", PLAN="short")
        r.begin()
        r.wait("第 1 步")
        r.wait("按 Enter 走这一步")
        time.sleep(1)
        count, goal = len(r.goals), r.goals[-1]
        time.sleep(1)
        self.assertGreater(len(r.goals), count)
        self.assertEqual(np.abs(r.goals[count:] - goal).max(), 0, "没有按 Enter 就不能动")
        while "现在合" not in r.text:
            asked = r.text.count("按 Enter 走这一步")
            r.type()
            end = time.time() + 5
            while r.text.count("按 Enter 走这一步") == asked and "现在合" not in r.text and time.time() < end:
                time.sleep(0.1)
            time.sleep(0.7)
        r.wait("收好了", 60)
        self.assertEqual(r.end(), 0, r.text)

    def test_miss_first(self):
        r = Run("粉", "--step", "--miss-first", PLAN="miss ok")  # miss：前方画面里球留在原处
        r.wait("【测试】第一次会在球的上方故意夹空")
        r.wait("运行时按 (Enter|Ctrl)")
        r.type()
        r.wait("故意夹空）")
        time.sleep(1)
        r.type()
        r.wait("里面没有球")
        r.wait("收好了", 90)
        self.assertEqual(r.end(), 0, r.text)
        picks = [(x["status"], x["reason"]) for x in r.log if x.get("tool") == "pick_and_place"]
        self.assertEqual(picks, [("failed", "not_grasped"), ("ok", None)])
        self.assertTrue(r.log[0]["test_miss_first"])

    def test_miss_first_needs_step_and_one_colour(self):
        for args in (["粉", "--miss-first"], ["--step", "--miss-first"], ["粉", "蓝", "--step", "--miss-first"]):
            r = Run(*args)
            self.assertEqual(r.end(), 2, r.text)
            self.assertEqual(r.events, [])

    def test_step_by_step_enter_at_another_time_stops(self):
        r = Run("粉", "--step", PLAN="short")
        r.begin()
        while len(r.goals) < 60:
            time.sleep(0.05)
        r.type()
        r.wait("手臂不在起始姿势|已经松力")
        self.assertIn("stopped", r.text)
        r.process.kill()

    def test_enter_stops_and_the_person_decides(self):
        r = Run("粉")
        r.begin()
        r.wait("手臂还没有连接|正在连接")
        while len(r.goals) < 150:
            time.sleep(0.05)
        r.type()
        r.wait("手臂不在起始姿势")
        count = len(r.goals)
        time.sleep(1.5)
        self.assertEqual(len(r.goals), count, "停下以后不能再动")
        self.assertNotIn("TORQUE off", r.events[-3:])
        r.type()  # 人看过了，让它回去
        r.wait("已经松力")
        r.end()
        self.assertEqual(r.events[-2:], ["TORQUE off", "PORT closed"])
        self.assertLess(np.abs(r.goals[-1][:5] - r.goals[0][:5]).max(), 1.5)

    def test_closed_terminal_keeps_torque(self):
        r = Run("粉")
        r.begin()
        while len(r.goals) < 150:
            time.sleep(0.05)
        r.process.send_signal(signal.SIGHUP)
        r.end()
        self.assertEqual(r.events[-1], "PORT closed")
        self.assertTrue(r.events[-2].startswith("GOAL"), "没有人扶着，不能松力")

    def test_camera_dies_halfway(self):
        r = Run("粉", FAULT="camera")
        r.begin()
        r.wait("hardware_error")
        r.wait("手臂不在起始姿势")
        self.assertNotIn("TORQUE off", r.events[-3:])
        r.type("松")
        r.wait("已经松力")
        self.assertEqual(r.end(), 1)

    def test_wrong_rest_pose_never_moves(self):
        r = Run(BAD_REST="1")
        r.begin()
        r.wait("不在录制时的起始姿势")
        self.assertEqual(r.end(), 1)
        self.assertEqual(len(r.goals), 0)
        self.assertEqual(r.events[-2:], ["TORQUE off", "PORT closed"])

    def test_quit_never_opens_the_port(self):
        r = Run()
        r.wait("运行时按 Enter")
        r.type("q")
        self.assertEqual(r.end(), 0)
        self.assertEqual(r.events, [])

    def test_look_only_never_opens_the_port(self):
        r = Run("--look")
        r.wait("看完按 Enter")
        self.assertIn("粉球：在垫子上，可以抓", r.text)
        self.assertRegex(r.text, "注意：.*斜了约 [89] 度")  # 这一天相机真的转过
        r.type()
        self.assertEqual(r.end(), 0)
        self.assertEqual(r.events, [])


if __name__ == "__main__":
    unittest.main()
