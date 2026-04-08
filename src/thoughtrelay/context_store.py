"""线程安全的 THOUGHTRELAYContext 存储，支持 TTL 过期。

提供每个框架集成都在重新发明的 ``_latent_store: dict[str, THOUGHTRELAYContext]``，
作为具有 TTL 清理和线程安全的正式 SDK 工具。

用法::

    import thoughtrelay

    store = thoughtrelay.ContextStore(default_ttl=300)
    ctx = thoughtrelay.think("hello", model="Qwen/...")
    store.store("task-1", ctx)
    ctx = store.get("task-1")   # TTL 过期后返回 None
"""

import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    from .context import THOUGHTRELAYContext


@dataclass
class _Entry:
    """存储的 THOUGHTRELAYContext 的内部包装器。"""

    context: "THOUGHTRELAYContext"
    stored_at: float
    ttl: float

    @property
    def is_expired(self) -> bool:
        return time.time() > self.stored_at + self.ttl


class ContextStore:
    """支持每个条目 TTL 的线程安全 THOUGHTRELAYContext 存储。

    默认 TTL 为 300 秒（5 分钟）——比 SessionManager 的 1 小时短，
    因为基于张量的上下文占用大量内存。

    参数:
        default_ttl: 存储条目的默认生存时间（秒）。
    """

    def __init__(self, default_ttl: float = 300.0):
        self._entries: Dict[str, _Entry] = {}
        self._lock = threading.Lock()
        self._default_ttl = default_ttl

    def store(self, key: str, context: "THOUGHTRELAYContext", ttl: Optional[float] = None) -> None:
        """在 *key* 下存储一个 THOUGHTRELAYContext，替换已有的条目。

        参数:
            key: 查找键（例如任务 ID、会话 ID）。
            context: 要存储的 THOUGHTRELAYContext。
            ttl: 每个条目的 TTL（秒）。``None`` 使用存储默认值。
        """
        entry = _Entry(
            context=context,
            stored_at=time.time(),
            ttl=ttl if ttl is not None else self._default_ttl,
        )
        with self._lock:
            self._entries[key] = entry

    def get(self, key: str) -> Optional["THOUGHTRELAYContext"]:
        """按键获取一个 THOUGHTRELAYContext，如果缺失或已过期则返回 ``None``。

        过期的条目在访问时被惰性移除。
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry.is_expired:
                del self._entries[key]
                return None
            return entry.context

    def remove(self, key: str) -> bool:
        """移除一个条目。如果条目存在则返回 ``True``。"""
        with self._lock:
            return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        """移除所有条目。"""
        with self._lock:
            self._entries.clear()

    def keys(self) -> List[str]:
        """返回所有活跃（未过期）条目的键。"""
        now = time.time()
        with self._lock:
            return [
                k for k, e in self._entries.items()
                if now <= e.stored_at + e.ttl
            ]

    def __contains__(self, key: str) -> bool:
        """检查 *key* 是否存在未过期的条目。"""
        return self.get(key) is not None

    def __len__(self) -> int:
        """活跃（未过期）条目的数量。"""
        return self.active_count

    def cleanup_expired(self) -> int:
        """移除所有过期条目。返回移除的数量。"""
        with self._lock:
            expired = [k for k, e in self._entries.items() if e.is_expired]
            for k in expired:
                del self._entries[k]
            return len(expired)

    @property
    def active_count(self) -> int:
        """活跃（未过期）条目的数量。"""
        now = time.time()
        with self._lock:
            return sum(1 for e in self._entries.values() if now <= e.stored_at + e.ttl)
