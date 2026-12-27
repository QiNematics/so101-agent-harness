"""claude -p 的接法。用一个假的 claude 程序，不联网，不用额度。"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agent.claude_cli import ClaudeCli  # noqa: E402
from agent.llm_planner import SYSTEM, TOOLS, follow  # noqa: E402
from agent.results import Color  # noqa: E402
from tests.agent.test_planner import Table  # noqa: E402

FAKE = """#!{python}
import json, os, sys
from pathlib import Path
here = Path(__file__).parent
if sys.argv[1:] == ["auth", "status"]:
    print((here / "status").read_text()); sys.exit()
if sys.argv[1:] == ["--version"]:
    print("fake"); sys.exit()
with open(here / "asked", "a") as f:
    f.write(json.dumps({{"args": sys.argv[1:], "text": sys.stdin.read(), "env": sorted(os.environ), "files": os.listdir()}}) + "\\n")
answers = (here / "answers").read_text().splitlines()
n = len((here / "asked").read_text().splitlines()) - 1
print(answers[n])
"""


def said(say="", *calls, **more):
    body = {"say": say, "calls": [{"tool": t, "args": a} for t, a in calls]}
    usage = {"input_tokens": 5, "cache_read_input_tokens": 100, "output_tokens": 20}
    return json.dumps({"is_error": False, "structured_output": body, "usage": usage, "total_cost_usd": 0.01} | more)


class Cli(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        program = self.folder / "claude"
        program.write_text(FAKE.format(python=sys.executable))
        program.chmod(0o755)
        self.login({"loggedIn": True, "authMethod": "claude.ai"})
        self.model = ClaudeCli(program=str(program))

    def login(self, status):
        (self.folder / "status").write_text(json.dumps(status))

    def answers(self, *lines):
        (self.folder / "answers").write_text("\n".join(lines))

    def asked(self):
        return [json.loads(x) for x in (self.folder / "asked").read_text().splitlines()]

    def test_a_whole_task(self):
        self.answers(
            said("", ("set_goal", {"collect": ["blue"]})),
            said("", ("go_home", {}), ("pick_and_place", {"color": "blue"})),
            said("蓝球收好了"),
        )
        table = Table()
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "x", "CLAUDECODE": "1"}):
            r = follow("只收蓝球", table.tools, self.model)
        self.assertTrue(r.done, r.help)
        self.assertEqual((table.picked, r.said, r.tokens_in, r.tokens_out), ([Color.BLUE], "蓝球收好了", 315, 60))
        first, _, last = self.asked()
        self.assertIn("人说：只收蓝球", first["text"])
        self.assertIn("pick_and_place", last["text"])
        self.assertIn('"blue": "in_box"', last["text"])
        self.assertFalse({"ANTHROPIC_API_KEY", "CLAUDECODE"} & set(first["env"]))
        self.assertEqual(first["files"], [])

    def test_it_can_only_answer(self):
        self.answers(said("好"))
        self.model.reply(SYSTEM, [], TOOLS)
        args = self.asked()[0]["args"]
        for option, value in (("--tools", ""), ("--setting-sources", ""), ("--model", "claude-opus-5-6")):
            self.assertEqual(args[args.index(option) + 1], value)
        for option in ("--safe-mode", "--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"):
            self.assertIn(option, args)
        self.assertNotIn("--fallback-model", args)

    def test_errors_stop_the_run(self):
        for line in (said(is_error=True, result="limit reached"), said(structured_output=None), "not json"):
            (self.folder / "asked").unlink(missing_ok=True)
            self.answers(line)
            table = Table()
            r = follow("收球", table.tools, self.model)
            self.assertIn("claude 没有", r.help)
            self.assertEqual(table.arm.sent, [])

    def test_only_a_plan_login_is_used(self):
        self.model.check_login()
        for status in ({"loggedIn": False, "authMethod": "none"}, {"loggedIn": True, "authMethod": "api_key"}, {"loggedIn": True, "authMethod": "console"}):
            self.login(status)
            with self.assertRaises(PermissionError):
                self.model.check_login()


if __name__ == "__main__":
    unittest.main()
