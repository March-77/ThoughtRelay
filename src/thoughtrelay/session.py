"""THOUGHTRELAY 会话管理。

会话跟踪代理对之间协商的通信状态。
"""

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .types import CommunicationMode, ModelIdentity


@dataclass
class Session:
    """一个活跃的 THOUGHTRELAY 通信会话。"""

    session_id: str = ""
    agents: List[str] = field(default_factory=list)
    identities: Dict[str, ModelIdentity] = field(default_factory=dict)
    mode: CommunicationMode = CommunicationMode.JSON
    created_at: float = 0.0
    ttl: float = 3600.0  # 默认 1 小时

    @property
    def is_expired(self) -> bool:
        return time.time() > self.created_at + self.ttl


class SessionManager:
    """支持过期管理的线程安全会话存储。"""

    def __init__(self, default_ttl: float = 3600.0):
        self._sessions: Dict[str, Session] = {}
        self._lock = threading.Lock()
        self._default_ttl = default_ttl

    def create(
        self,
        agents: List[str],
        identities: Dict[str, ModelIdentity],
        mode: CommunicationMode,
        ttl: Optional[float] = None,
    ) -> Session:
        """创建一个新会话。

        参数:
            agents: 参与的代理 ID 列表。
            identities: agent_id → ModelIdentity 的映射。
            mode: 协商的通信模式。
            ttl: 会话生存时间（秒）。

        返回:
            新创建的 Session。
        """
        session = Session(
            session_id=uuid.uuid4().hex,
            agents=agents,
            identities=identities,
            mode=mode,
            created_at=time.time(),
            ttl=ttl if ttl is not None else self._default_ttl,
        )
        with self._lock:
            self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> Optional[Session]:
        """按 ID 获取会话，如果过期或不存在则返回 None。"""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if session.is_expired:
                del self._sessions[session_id]
                return None
            return session

    def invalidate(self, session_id: str) -> bool:
        """移除一个会话。如果会话存在则返回 True。"""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def find(self, agent_id: str) -> List[Session]:
        """查找涉及指定代理的所有活跃会话。"""
        with self._lock:
            return [
                s for s in self._sessions.values()
                if agent_id in s.agents and not s.is_expired
            ]

    def cleanup_expired(self) -> int:
        """移除所有过期会话。返回移除的会话数量。"""
        with self._lock:
            expired = [
                sid for sid, s in self._sessions.items()
                if s.is_expired
            ]
            for sid in expired:
                del self._sessions[sid]
            return len(expired)

    @property
    def active_count(self) -> int:
        """活跃（未过期）会话的数量。"""
        with self._lock:
            return sum(1 for s in self._sessions.values() if not s.is_expired)
