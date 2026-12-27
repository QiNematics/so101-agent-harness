"""从头到尾跑 run_round_test.sh：模拟的手臂，不开窗口。约 3 分钟，单独运行：

scripts/test_without_hardware.sh -p "sim_round.py"
"""

import csv
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation/round_test"))
import round_test  # noqa: E402


class Program:
    def __init__(self, folder, *args, views=1, plan="ok ok ok", script="run_round_test.sh"):
        (folder / "env.sh").write_text(
            "export FOLLOWER_PORT=/dev/simulated-arm FOLLOWER_ID=follower\n"
            "export WRIST_CAM=/dev/fake-wrist-video-index0 FRONT_CAM=/dev/fake-front-video-index0\n"
        )
        env = os.environ | {
            "ARM_ENV": str(folder / "env.sh"), "EVENTS": str(folder / "events"), "PLAN": plan, "VIEWS": str(views),
            "ENTRY": str(ROOT / "tests/robot/sim_entry.py"), "ROUND_ENTRY": str(Path(__file__).with_name("sim_round_entry.py")),
            "ROUND_FOLDER": str(folder / "rounds"), "ROUND_FREEZE": str(folder / "freeze.json"), "ORDER": "green blue pink" if {"第5轮", "第7轮"} & set(args) else "pink blue green", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2",
        }  # fmt: skip
        env.pop("DISPLAY", None)
        self.process = subprocess.Popen(["bash", str(ROOT / "scripts" / script), *args], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, start_new_session=True)  # fmt: skip
        self.text, self.seen = "", 0
        threading.Thread(target=self._collect, daemon=True).start()

    def _collect(self):
        while chunk := os.read(self.process.stdout.fileno(), 4096):
            self.text += chunk.decode(errors="replace")

    def wait(self, pattern, seconds=150):
        end = time.time() + seconds
        while time.time() < end:
            if found := re.search(pattern, self.text[self.seen :]):
                self.seen += found.end()
                return time.sleep(0.3)
            if self.process.poll() is not None and time.time() < end - 1:
                end = time.time() + 1
            time.sleep(0.05)
        raise AssertionError(f"没有等到“{pattern}”：\n{self.text[-3000:]}")

    def answer(self, pattern, text):
        self.wait(pattern)
        self.process.stdin.write((text + "\n").encode())
        self.process.stdin.flush()


class Rounds(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def rows(self):
        with open(self.folder / "rounds/results.csv", newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def test_not_frozen(self):
        p = Program(self.folder)
        p.wait("还没有冻结")
        self.assertFalse((self.folder / "events").exists())

    def test_one_ball_alone(self):
        p = Program(self.folder, "第5轮", plan="ok")
        p.wait(r"\[画面\] 准备")
        p.wait(r"\[画面\] 第 5 轮的绿球")
        p.answer("要收：绿球，每个最多试 4 次，检查每次挪手之前等你按 Enter[\\s\\S]*也会停", "")
        p.wait("收好了")
        p.process.wait(60)
        self.assertFalse((self.folder / "rounds/results.csv").exists())

    def test_the_way_home_with_all_three(self):
        p = Program(self.folder, "回家路线", plan="ok ok ok")
        p.wait(r"\[画面\] 准备")
        p.wait(r"\[画面\] 第 4 轮的粉球、蓝球、绿球")
        p.answer("要收：粉球、蓝球、绿球", "")
        p.wait("三个球都收好了")
        p.process.wait(60)

    def test_two_rounds_with_a_break(self):
        (self.folder / "freeze.json").write_text(json.dumps({"sha256": round_test.prints()}))
        p = Program(self.folder, plan="ok miss ok ok")
        p.wait(r"\[画面\] 准备")
        p.wait(r"\[画面\] 第 1/10 轮")
        p.answer("运行时按 Enter", "")
        p.wait("和你看到的一样吗")
        os.killpg(p.process.pid, signal.SIGKILL)  # 问到一半终端没了：下次先补上这一轮

        p = Program(self.folder, views=1)
        p.answer("粉球、蓝球、绿球。和你看到的一样吗", "y")
        p.answer("输入数字", "1")
        p.wait("记下了：成功")
        p.wait(r"\[画面\] 第 2/10 轮")
        p.answer("运行时按 Enter", "")
        p.wait("回起始姿势")
        time.sleep(6)
        p.answer("", "")  # 有猫：按 Enter 停下
        p.answer("手臂不在起始姿势", "")
        p.answer("和你看到的一样吗", "y")
        p.answer("输入数字", "2")
        p.answer("一句话", "猫碰到了手臂")
        p.wait("记下了：意外，重做")
        p.answer("Enter 做下一轮", "")
        p.wait(r"\[画面\] 第 2/10 轮（重做）")
        p.wait("窗口关了")

        one, two = self.rows()
        self.assertEqual([one[f"{c}次数"] for c in ("粉球", "蓝球", "绿球")], ["1", "2", "1"])
        self.assertIn("已经松力", one["松力"])
        self.assertEqual((two["轮"], two["人停下"], two["原因类别"], two["备注"]), ("2", "是", "外来的意外", "猫碰到了手臂"))
        p = Program(self.folder, "统计")
        p.wait("做完 1/10 轮。因为外来意外重做 1 次")


if __name__ == "__main__":
    unittest.main()
