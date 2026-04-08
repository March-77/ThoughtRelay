"""THOUGHTRELAY 跨模型通信的 JSON 回退。

当模型不兼容潜在通信时，代理回退到结构化 JSON 消息。
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict

from .types import THOUGHTRELAY_VERSION_STRING


@dataclass
class JSONMessage:
    """用于跨模型通信的 JSON 回退消息。"""

    thoughtrelay_version: str = THOUGHTRELAY_VERSION_STRING
    session_id: str = ""
    source_agent_id: str = ""
    target_agent_id: str = ""
    content: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "thoughtrelay_version": self.thoughtrelay_version,
            "session_id": self.session_id,
            "source_agent_id": self.source_agent_id,
            "target_agent_id": self.target_agent_id,
            "content": self.content,
        }
        if self.extra:
            d["extra"] = self.extra
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "JSONMessage":
        return cls(
            thoughtrelay_version=d.get("thoughtrelay_version", THOUGHTRELAY_VERSION_STRING),
            session_id=d.get("session_id", ""),
            source_agent_id=d.get("source_agent_id", ""),
            target_agent_id=d.get("target_agent_id", ""),
            content=d.get("content", ""),
            extra=d.get("extra", {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, data: str) -> "JSONMessage":
        return cls.from_dict(json.loads(data))

