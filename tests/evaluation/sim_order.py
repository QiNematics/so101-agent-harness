"""从头到尾跑 run_order_test.sh：模拟的手臂，假的 claude 程序，不开窗口。约 2 分钟，单独运行：

scripts/test_without_hardware.sh -p "sim_order.py"
"""

import csv
import json
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation/order_test"))
import order_test  # noqa: E402

from tests.agent.test_claude_cli import FAKE, said  # noqa: E402
from tests.evaluation.sim_round import Program  # noqa: E402


def pick(color, *before):
    return said(f"现在收 {color}", *before, ("go_home", {}), ("pick_and_place", {"color": color}))


class Orders(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.claude = self.folder / "claude"
        self.claude.write_text(FAKE.format(python=sys.executable))
        self.claude.chmod(0o755)
        (self.folder / "status").write_text(json.dumps({"loggedIn": True, "authMethod": "claude.ai"}))

    def program(self, *args, answers=(), views=1, plan="ok ok"):
        (self.folder / "asked").write_text("")
        (self.folder / "answers").write_text("\n".join(answers))
        extra = {"CLAUDE_PROGRAM": str(self.claude), "ORDER_FOLDER": str(self.folder / "orders"), "ORDER_FREEZE": str(self.folder / "freeze.json"),
                 "ORDER_ENTRY": str(Path(__file__).with_name("sim_order_entry.py"))}  # fmt: skip
        with mock.patch.dict(os.environ, extra):
            return Program(self.folder, *args, views=views, plan=plan, script="run_order_test.sh")

    def rows(self):
        with open(self.folder / "orders/results.csv", newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def test_not_frozen(self):
        self.program().wait("还没有冻结")
        self.assertFalse((self.folder / "events").exists())

    def test_one_order_a_break_and_no_quota(self):
        (self.folder / "freeze.json").write_text(json.dumps({"sha256": order_test.prints()}))
        goal = ("set_goal", {"collect": ["pink", "blue"]})
        p = self.program(answers=[said("", ("observe", {})), pick("pink", goal), pick("blue"), pick("blue"), said("收好了")], plan="ok miss ok")
        p.wait(r"\[画面\] 准备")
        p.wait(r"\[画面\] 第 1/10 条")
        p.answer("没让你按的时候", "")
        p.wait("它要收：粉球、蓝球。留下不碰：绿球")
        time.sleep(0.7)  # 问题刚出现时按的 Enter 不算
        p.answer("", "")
        p.wait("和你看到的一样吗", 200)
        os.killpg(p.process.pid, signal.SIGKILL)  # 问到一半终端没了：下次先补上这一条

        limit = said(is_error=True, structured_output=None, result="You've hit your session limit · resets 3pm")
        p = self.program(answers=[limit])
        p.answer("粉球在盒子里，蓝球在盒子里，绿球在垫子上。和你看到的一样吗", "y")
        p.answer("输入数字", "1")
        p.wait("记下了：成功")
        p.wait(r"\[画面\] 第 2/10 条")
        p.answer("没让你按的时候", "")
        p.answer("和你看到的一样吗", "y")
        p.answer("输入数字", "1")
        p.wait("记下了：重做")
        p.wait("额度用完了，先停在这里")
        p.process.wait(60)

        one, two = self.rows()
        self.assertEqual((one["目标"], one["先后"], one["次数"], one["做完"], one["green"]), ("pink blue", "pink blue", "pink:1 blue:2", "是", "on_mat"))
        self.assertEqual((two["轮"], two["手臂动过"], two["原因类别"]), ("2", "否", "额度用完"))
        p = self.program()
        p.wait(r"\[画面\] 第 2/10 条（重做）")
        os.killpg(p.process.pid, signal.SIGKILL)
        self.program("统计").wait("做完 1/10 条。重做 1 次")


if __name__ == "__main__":
    unittest.main()
