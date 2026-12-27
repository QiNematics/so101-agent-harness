"""用电脑上的 Claude Code（claude -p）当大模型，走 Claude 套餐的额度，不用密钥。

它在这里只会“回答”：没有任何自带工具，不读项目设定、CLAUDE.md、技能和 MCP，不保存对话，在一个空文件夹里运行。
它想调用我们的工具时，只是按规定的格式写出来；真正执行的是 llm_planner.py。
每次都把整个对话重新发一遍，所以两次之间没有状态。
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .llm import Call, Reply, Tool, Turn

# 只把这些环境变量交给它。特别是不给 ANTHROPIC_API_KEY：有密钥时会改成按量收费
KEEP = ("HOME", "PATH", "USER", "LANG", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
FORMAT = """

你不能直接执行工具。每次只回答一个 JSON 对象，程序会替你执行，再把结果告诉你：
- say：对人说的话，可以是空的。
- calls：现在要调用的工具，按顺序，每个写 tool 和 args。说完了，或者要问人，就写空列表。
可以用的工具：
"""


def find_program() -> str:
    """CLAUDE_PROGRAM、PATH 里的 claude，或者桌面应用自带的最新一个。"""
    if found := os.environ.get("CLAUDE_PROGRAM") or shutil.which("claude"):
        return found
    inside = [p for p in (Path.home() / ".config/Claude/claude-code").glob("*/*/claude") if p.is_file()]
    if not inside:
        raise FileNotFoundError("没有找到 claude 程序")
    return str(max(inside, key=lambda p: p.stat().st_mtime))


def schema(tools: list[Tool]) -> dict:
    call = [
        {"type": "object", "properties": {"tool": {"const": t.name}, "args": t.args}, "required": ["tool", "args"], "additionalProperties": False}
        for t in tools
    ]
    return {
        "type": "object",
        "properties": {"say": {"type": "string"}, "calls": {"type": "array", "items": {"anyOf": call}}},
        "required": ["say", "calls"], "additionalProperties": False,
    }  # fmt: skip


def as_prompt(turns: list[Turn]) -> str:
    """整个对话写成文字。"""
    lines = []
    for turn in turns:
        if turn.user:
            lines.append(f"人说：{turn.user}")
        if turn.reply:
            calls = [{"tool": c.name, "args": c.args} for c in turn.reply.calls]
            lines.append("你回答：" + json.dumps({"say": turn.reply.text, "calls": calls}, ensure_ascii=False))
        for _, result in turn.results:
            lines.append("工具结果：" + json.dumps(result, ensure_ascii=False))
    return "\n".join([*lines, "现在给出你的下一个回答。"])


class ClaudeCli:
    def __init__(self, model: str = "claude-opus-5-6", effort: str = "low", program: str | None = None, timeout: float = 55.0):
        self.model, self.effort, self.timeout = model, effort, timeout
        self.program = program or find_program()
        self.facts: list[dict] = []  # 每次回答的用量，只用来记录

    def _run(self, args: list[str], text: str = "") -> subprocess.CompletedProcess:
        env = {k: os.environ[k] for k in KEEP if k in os.environ}
        with tempfile.TemporaryDirectory() as empty:
            return subprocess.run([self.program, *args], input=text, capture_output=True, text=True, env=env, cwd=empty, timeout=self.timeout)

    def check_login(self) -> None:
        """必须是 Claude 套餐登录，不能是密钥，免得另外收费。"""
        out = self._run(["auth", "status"]).stdout
        status = json.loads(out) if out.strip().startswith("{") else {}
        if not status.get("loggedIn"):
            raise PermissionError("claude 还没有登录")
        if status.get("authMethod") != "claude.ai":
            raise PermissionError(f"claude 不是用套餐登录的（{status.get('authMethod')}），可能会另外收费，所以没有运行")

    def reply(self, system: str, turns: list[Turn], tools: list[Tool]) -> Reply:
        about = "\n".join(f"- {t.name}：{t.about} args：{json.dumps(t.args, ensure_ascii=False)}" for t in tools)
        done = self._run(
            ["-p", "--model", self.model, "--effort", self.effort, "--system-prompt", system + FORMAT + about,
             "--json-schema", json.dumps(schema(tools), ensure_ascii=False), "--output-format", "json",
             "--tools", "", "--safe-mode", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence"],
            as_prompt(turns),
        )  # fmt: skip
        try:
            answer = json.loads(done.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"claude 没有回答：{(done.stderr or done.stdout)[-300:]}") from None
        said = answer.get("structured_output")
        if answer.get("is_error") or not isinstance(said, dict):
            raise RuntimeError(f"claude 没有给出决定：{str(answer.get('result'))[:300]}")
        usage = answer.get("usage") or {}
        seen = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        self.facts.append({"usage": usage, "list_price_usd": answer.get("total_cost_usd"), "models": sorted(answer.get("modelUsage") or {})})
        calls = tuple(Call(f"c{i}", c["tool"], c["args"]) for i, c in enumerate(said["calls"]))
        return Reply(said["say"], calls, seen, usage.get("output_tokens") or 0, answer)
