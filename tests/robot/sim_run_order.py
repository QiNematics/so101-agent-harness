"""run_agent.sh --order 从头到尾：模拟的手臂，假的 claude 程序。单独运行：

scripts/test_without_hardware.sh -p "sim_run_order.py"
"""

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tests.agent.test_claude_cli import FAKE, said
from tests.robot.sim_run_agent import Run


def pick(color):
    return said(f"现在收 {color}", ("go_home", {}), ("pick_and_place", {"color": color}))


class Order(unittest.TestCase):
    def start(self, *answers, login=True, order="留下粉球，其他都收", **env):
        self.claude = Path(tempfile.mkdtemp())
        program = self.claude / "claude"
        program.write_text(FAKE.format(python=sys.executable))
        program.chmod(0o755)
        (self.claude / "status").write_text(json.dumps({"loggedIn": login, "authMethod": "claude.ai"}))
        (self.claude / "answers").write_text("\n".join(answers))
        return Run("--order", order, CLAUDE_PROGRAM=str(program), ORDER="blue green pink", **env)

    def test_two_balls_with_one_miss(self):
        goal = said("", ("observe", {}), ("set_goal", {"collect": ["blue", "green"]}), ("go_home", {}), ("pick_and_place", {"color": "blue"}))
        r = self.start(goal, pick("blue"), pick("green"), said("蓝球和绿球收好了"), PLAN="miss ok ok")
        r.begin()
        r.wait("要收：蓝球、绿球。留下不碰：粉球")
        time.sleep(1.5)
        self.assertEqual(r.goals.size, 0, "确认目标之前手臂不能动")
        r.type()
        r.wait("大模型说：蓝球和绿球收好了", 240)
        self.assertEqual(r.end(), 0, r.text)
        self.assertEqual([e for e in r.events if e.startswith("PICK")], ["PICK blue miss", "PICK blue ok", "PICK green ok"])
        self.assertEqual(r.events[-2:], ["TORQUE off", "PORT closed"])
        self.assertIn({"goal": ["blue", "green"], "said": "蓝球和绿球收好了"}, [{k: x.get(k) for k in ("goal", "said")} for x in r.log])

    def test_wrong_goal_is_refused_by_the_person(self):
        r = self.start(said("", ("set_goal", {"collect": ["pink"]})))
        r.begin()
        r.wait("它要收：粉球")
        time.sleep(0.7)
        r.process.send_signal(2)
        r.wait("已经松力")
        self.assertEqual(r.end(), 1, r.text)
        self.assertEqual(r.goals.size, 0)

    def test_enter_while_it_moves_still_stops(self):
        r = self.start(said("", ("set_goal", {"collect": ["blue"]}), ("go_home", {}), ("pick_and_place", {"color": "blue"})))
        r.begin()
        r.wait("它要收：蓝球")
        time.sleep(0.7)
        r.type()
        while len(r.goals) < 90:
            time.sleep(0.05)
        r.type()
        r.wait("手臂不在起始姿势")
        r.type()
        r.wait("已经松力")
        self.assertEqual(r.end(), 1, r.text)

    def test_a_question_moves_nothing(self):
        r = self.start(said("你要收哪个球？"), order="收一下那个球")
        r.begin()
        r.wait("需要你处理：你要收哪个球")
        self.assertEqual(r.end(), 1, r.text)
        self.assertEqual(r.goals.size, 0)

    def test_without_login_nothing_is_opened(self):
        r = self.start(login=False)
        r.wait("大模型用不了：claude 还没有登录")
        self.assertEqual(r.end(), 1, r.text)
        self.assertEqual(r.events, [])


if __name__ == "__main__":
    unittest.main()
