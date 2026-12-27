"""大模型的接口。换模型只要写一个有 reply() 的类，规划器（llm_planner.py）不用改。

对话记录用这里自己的格式，不用任何一家的格式；每家的类自己转换。
这里不读密钥，也不联网。
"""

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Call:
    """大模型想调用一个工具。args 是它写的，可能是错的，用之前要检查。"""

    id: str
    name: str
    args: dict


@dataclass(frozen=True)
class Reply:
    """大模型的一次回答。没有 calls 就是它说完了。"""

    text: str = ""
    calls: tuple[Call, ...] = ()
    tokens_in: int = 0
    tokens_out: int = 0
    raw: Any = None  # 那一家的原始回答。有的模型要求下一次原样带回去


@dataclass(frozen=True)
class Turn:
    """对话里的一步，三种里的一种：人说的话、大模型的回答、工具的结果。"""

    user: str = ""
    reply: Reply | None = None
    results: tuple[tuple[str, dict], ...] = ()  # （Call.id，结果）


@dataclass(frozen=True)
class Tool:
    name: str
    about: str
    args: dict = field(default_factory=lambda: {"type": "object", "properties": {}, "required": [], "additionalProperties": False})


class Model(Protocol):
    def reply(self, system: str, turns: list[Turn], tools: list[Tool]) -> Reply:
        """回答一次。连不上、超时、拒绝回答或者回答不完整，都抛异常，不要返回半个回答。"""
