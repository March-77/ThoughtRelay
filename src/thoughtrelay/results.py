"""THOUGHTRELAY Easy API 的结果类型。

``ThinkResult`` 和 ``GenerateResult`` 提供稳定的返回类型，
可以增加新字段而不改变函数签名。

    result = thoughtrelay.think("prompt", model="...")
    result.context          # THOUGHTRELAYContext
    result.metrics          # ThinkMetrics 或 None
    result.past_key_values  # 委托给 context

    result = thoughtrelay.generate("prompt", model="...")
    print(result)           # 有效 — GenerateResult 是 str 的子类
    result.metrics          # GenerateMetrics 或 None
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional

if TYPE_CHECKING:
    from .context import THOUGHTRELAYContext
    from .metrics import GenerateMetrics, ThinkMetrics


@dataclass
class InspectResult:
    """``thoughtrelay.inspect()`` 的结果 — 已解码的 THOUGHTRELAY 线负载元数据。"""

    version: int = 0
    flags: int = 0
    compressed: bool = False
    has_map: bool = False
    kv_cache: bool = False
    payload_length: int = 0
    metadata_length: int = 0
    model_id: str = ""
    hidden_dim: int = 0
    num_layers: int = 0
    payload_type: str = ""
    dtype: str = ""
    tensor_shape: List[int] = field(default_factory=list)
    mode: str = ""
    session_id: str = ""
    source_agent_id: str = ""
    target_agent_id: str = ""
    thoughtrelay_map_id: str = ""
    extra: Dict[str, str] = field(default_factory=dict)
    raw_size: int = 0


class ThinkResult:
    """``thoughtrelay.think()`` 的结果。

    包装一个 :class:`THOUGHTRELAYContext` 及可选的指标。属性访问委托给
    底层上下文，因此现有代码如 ``result.past_key_values`` 继续正常工作。

    支持元组解包以保持向后兼容::

        context, metrics = thoughtrelay.think(..., collect_metrics=True)
    """

    __slots__ = ("context", "metrics")

    def __init__(
        self, context: "THOUGHTRELAYContext", metrics: Optional["ThinkMetrics"] = None
    ) -> None:
        self.context: "THOUGHTRELAYContext" = context
        self.metrics: Optional["ThinkMetrics"] = metrics

    # --- 向后兼容：将属性访问委托给 context ---

    def __getattr__(self, name: str) -> Any:
        # 仅在 ThinkResult 自身找不到该属性时调用
        return getattr(self.context, name)

    # --- 向后兼容：元组解包 ---

    def __iter__(self) -> Iterator:
        """支持 ``context, metrics = thoughtrelay.think(...)``。"""
        return iter((self.context, self.metrics))

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        return (
            f"ThinkResult(context={self.context!r}, "
            f"metrics={'...' if self.metrics else None})"
        )


class GenerateResult(str):
    """``thoughtrelay.generate()`` 的结果。

    继承 :class:`str`，因此所有字符串操作都透明生效。
    通过 ``.metrics`` 属性访问指标::

        result = thoughtrelay.generate("prompt", model="...")
        print(result)           # 打印生成的文本
        len(result)             # 字符串长度
        result.metrics          # GenerateMetrics 或 None
    """

    metrics: Optional["GenerateMetrics"]

    def __new__(
        cls,
        text: str = "",
        metrics: Optional["GenerateMetrics"] = None,
    ) -> "GenerateResult":
        instance = super().__new__(cls, text)
        instance.metrics = metrics  # type: ignore[attr-defined]
        return instance

    def __repr__(self) -> str:
        text_preview = str(self)[:80]
        if len(str(self)) > 80:
            text_preview += "..."
        return (
            f"GenerateResult({text_preview!r}, "
            f"metrics={'...' if self.metrics else None})"
        )
