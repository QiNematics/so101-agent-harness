"""从头到尾跑 run_three_balls.sh：模拟的手臂，不开窗口。单独运行：

scripts/test_without_hardware.sh -p "sim_three.py"
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.evaluation.sim_round import Program


class Three(unittest.TestCase):
    def test_new_model(self):
        folder = Path(tempfile.mkdtemp())
        extra = {"THREE_FOLDER": str(folder / "three"), "THREE_ENTRY": str(Path(__file__).with_name("sim_three_entry.py"))}
        with mock.patch.dict(os.environ, extra):
            p = Program(folder, "2", plan="ok short ok", script="run_three_balls.sh")
            p.wait(r"\[画面\] 摆法 2，act_marked_near")
            p.wait("正在加载模型 act_marked_near 100000")
            p.answer("运行时按 Enter", "")
            p.wait("三个球都收好了", 200)
            p.wait("蓝球：合拢前偏 .* cm，挪了 [1-9] 步，夹住")
            p.wait(r"绿球：合拢前偏 0\.\d cm，不用修正，夹住")
            p.wait("act_marked_near 一共 3 次合拢")


if __name__ == "__main__":
    unittest.main()
