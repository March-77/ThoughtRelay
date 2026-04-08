"""THOUGHTRELAYContext — 用元数据包装 KV-cache，提供高级 API。"""

from dataclasses import dataclass
from typing import Any


@dataclass(kw_only=True)
class THOUGHTRELAYContext:
    """由 think() 生成的潜在上下文，供 generate() 或另一个 think() 消费。

    持有一个 KV-cache（张量引用，非拷贝）以及用于兼容性检查和
    可选序列化的元数据。

    同进程使用永远不需要序列化——只需在 think() 和 generate()
    调用之间传递上下文对象。仅在跨进程传输时使用
    to_bytes()/from_bytes()。
    """

    past_key_values: Any
    """DynamicCache 或按层组织的 (K, V) 张量的旧式元组。"""

    model_hash: str
    """源模型配置的 SHA-256 哈希值，用于兼容性检查。"""

    num_steps: int
    """生成此上下文所用的潜在思考步数。"""

    seq_len: int
    """当前 KV-cache 序列长度（缓存的总 token 数）。"""

    model_family: str = ""
    """模型架构族，例如 'qwen2'、'llama'。"""

    hidden_dim: int = 0
    """模型隐藏维度。"""

    num_layers: int = 0
    """Transformer 层数。"""

    last_hidden_state: Any = None
    """来自 think() 的最后一个隐藏状态 [1, D]，用于跨模型投影。"""

    def to_bytes(
        self,
        session_id: str = "",
        source_agent_id: str = "",
        target_agent_id: str = "",
        model_id: str = "",
    ) -> bytes:
        """将此上下文序列化为 THOUGHTRELAY 线格式，用于跨进程传输。

        参数:
            session_id: THOUGHTRELAY 会话标识符。
            source_agent_id: 发送方代理标识符。
            target_agent_id: 接收方代理标识符。
            model_id: 模型标识符字符串。

        返回:
            包含 KV-cache 和元数据的 THOUGHTRELAY 编码字节。
        """
        from .types import (
            THOUGHTRELAYMetadata,
            CommunicationMode,
            DataType,
            PayloadType,
        )
        from .codec import encode_kv_cache
        from .kv_cache import serialize_kv_cache

        # 这些字段存储在 proto 的 `extra` 中（而非一级 proto 字段），
        # 因为它们是 SDK 私有的上下文元数据，不属于线格式契约的一部分。
        # 其他实现可以忽略它们。from_bytes() 会读取它们用于身份验证。
        extra = {
            "model_hash": self.model_hash,
            "model_family": self.model_family,
            "num_steps": str(self.num_steps),
        }

        kv_bytes, kv_header = serialize_kv_cache(self.past_key_values)

        # 将实际 KV-cache dtype 映射到线格式 DataType
        _dtype_map = {"float32": DataType.FLOAT32, "float16": DataType.FLOAT16, "bfloat16": DataType.BFLOAT16}
        actual_dtype = _dtype_map.get(kv_header.dtype, DataType.FLOAT32)

        metadata = THOUGHTRELAYMetadata(
            session_id=session_id,
            source_agent_id=source_agent_id,
            target_agent_id=target_agent_id,
            model_id=model_id,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            payload_type=PayloadType.KV_CACHE,
            dtype=actual_dtype,
            mode=CommunicationMode.LATENT,
            extra=extra,
        )

        return encode_kv_cache(kv_bytes, metadata)

    @classmethod
    def from_bytes(cls, data: bytes, device: str = "cpu") -> "THOUGHTRELAYContext":
        """将 THOUGHTRELAY 线格式字节反序列化为 THOUGHTRELAYContext。

        注意：``last_hidden_state`` **不会被**序列化，在恢复的上下文中将为
        ``None``。不支持通过序列化上下文进行跨模型 Rosetta Stone 传输
        ——请使用进程内传输。

        参数:
            data: THOUGHTRELAY 编码字节（来自 to_bytes()）。
            device: 张量的目标设备（'cpu'、'cuda' 等）。

        返回:
            包含 DynamicCache 的恢复后的 THOUGHTRELAYContext。
        """
        from .codec import decode as thoughtrelay_decode
        from .kv_cache import deserialize_kv_cache, legacy_to_dynamic_cache

        msg = thoughtrelay_decode(data)
        extra = msg.metadata.extra

        legacy_kv, kv_header = deserialize_kv_cache(msg.payload, device=device)
        past_kv = legacy_to_dynamic_cache(legacy_kv)

        return cls(
            past_key_values=past_kv,
            model_hash=extra.get("model_hash", ""),
            num_steps=int(extra.get("num_steps", "0")),
            seq_len=kv_header.seq_len,
            model_family=extra.get("model_family", ""),
            hidden_dim=msg.metadata.hidden_dim,
            num_layers=msg.metadata.num_layers,
        )
