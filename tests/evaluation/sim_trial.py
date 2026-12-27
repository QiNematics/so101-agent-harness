"""从头到尾跑 run_new_model.sh：模拟的手臂，不开窗口。约 2 分钟，单独运行：

scripts/test_without_hardware.sh -p "sim_trial.py"
"""

import csv
import json
import os
import signal
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from tests.evaluation.sim_round import Program

ROOT = Path(__file__).resolve().parents[2]


class Trial(Program):
    def __init__(self, folder, *args, plan="ok"):
        (folder / "env.sh").write_text(
            "export FOLLOWER_PORT=/dev/simulated-arm FOLLOWER_ID=follower\n"
            "export WRIST_CAM=/dev/fake-wrist-video-index0 FRONT_CAM=/dev/fake-front-video-index0\n"
        )
        env = os.environ | {
            "ARM_ENV": str(folder / "env.sh"), "EVENTS": str(folder / "events"), "PLAN": plan, "TRIAL_FOLDER": str(folder / "trial"),
            "ENTRY": str(ROOT / "tests/robot/sim_entry.py"), "TRIAL_ENTRY": str(Path(__file__).with_name("sim_trial_entry.py")),
            "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2",
        }  # fmt: skip
        env.pop("DISPLAY", None)
        self.process = subprocess.Popen(["bash", str(ROOT / "scripts/run_new_model.sh"), *args], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, start_new_session=True)  # fmt: skip
        self.text, self.seen = "", 0
        threading.Thread(target=self._collect, daemon=True).start()


class NewModel(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def rows(self):
        with open(self.folder / "trial/results.csv", newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def test_good_then_stopped_terminal_then_continue(self):
        p = Trial(self.folder)
        p.wait(r"\[画面\] 准备")
        p.wait(r"\[画面\] 第 1/9 次：抓粉球（右下角）")
        p.answer("要收：粉球，每个最多试 1 次", "")
        p.wait("程序认为它在盒子里")
        os.killpg(p.process.pid, signal.SIGKILL)  # 问到一半终端没了：下次先补上这一次

        p = Trial(self.folder)
        p.answer("它真的在盒子里吗", "y")
        p.answer("输入数字", "1")
        p.answer("有别的情况", "")
        p.wait(r"\[画面\] 准备")  # 重新启动就重新看相机
        p.wait(r"\[画面\] 第 2/9 次：抓蓝球（右下角左边）")
        p.answer("要收：蓝球", "q")
        p.wait("手臂没有开始动")
        p.answer("Enter 继续", "q")
        p.wait("试了 1/9 次")
        row = self.rows()[0]
        self.assertEqual((row["次"], row["球"], row["模型"], row["步"], row["进了盒子"], row["合拢前碰球"]), ("1", "粉球", "act_marked_near", "100000", "是", "没有"))
        log = next((self.folder / "trial/runs").glob("*/log.jsonl")).read_text().splitlines()
        start = json.loads(log[0])
        self.assertEqual((start["model"], start["checkpoint"], start["tries"], start["check"]), ("act_marked_near", 100000, 1, True))
        self.assertEqual(len(list((self.folder / "trial").glob("setup_*.json"))), 1)

    def test_miss_is_not_tried_again(self):
        p = Trial(self.folder, plan="miss ok")
        p.answer("要收：粉球", "")
        p.wait("需要你处理")
        p.wait("程序认为它不在盒子里")
        p.answer("真的在盒子里吗", "n")
        p.answer("输入数字", "2")
        p.answer("有别的情况", "推走了")
        p.answer("Enter 继续", "q")
        p.wait("右下角两个范围：进了盒子 0/1，合拢前碰到球 1 次")
        self.assertEqual((self.rows()[0]["备注"], self.rows()[0]["合拢前碰球"]), ("推走了", "碰到要抓的球"))
        self.assertEqual([e for e in (self.folder / "events").read_text().splitlines() if "PICK" in e].__len__(), 1)


if __name__ == "__main__":
    unittest.main()
