"""THOUGHTRELAY 数据类型与 dataclass 定义。"""

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


# --- 常量 ---
#
# 版本语义：
#   PROTOCOL_VERSION（头部第 2 字节）—— 标识固定头格式。
#     仅在 12 字节头部布局变更时才改变（极端手段）。
#     解码器必须拒绝未知版本字节的消息。
#   THOUGHTRELAY_VERSION_HEADER —— 传输绑定版本（HTTP THOUGHTRELAY-Version 头）。
#   THOUGHTRELAY_VERSION_STRING —— SDK/协议功能版本（握手时使用 thoughtrelay_version）。
#     用于能力通告，而非线路格式门控。

MAGIC = b"\x41\x56"  # "AV"
PROTOCOL_VERSION = 0x01
HEADER_SIZE = 12  # 2 魔数 + 1 版本 + 1 标志 + 4 载荷长度 + 4 元数据长度

CONTENT_TYPE = "application/thoughtrelay+binary"
THOUGHTRELAY_VERSION_HEADER = "0.1"
THOUGHTRELAY_VERSION_STRING = "0.1.0"

# 标志位常量 —— 快速路由提示。
# 如果设置了 FLAG_KV_CACHE，则 metadata.payload_type 必须为 KV_CACHE。
# 解码器应验证一致性；冲突时以元数据为准。
FLAG_COMPRESSED = 0x01
FLAG_HAS_MAP = 0x02
FLAG_KV_CACHE = 0x04


# --- 枚举 ---


class CompressionLevel(enum.Enum):
    """THOUGHTRELAY 规范中的 Zstd 压缩级别。"""

    NONE = 0
    FAST = 1
    BALANCED = 3
    MAX = 19


class PayloadType(enum.IntEnum):
    """THOUGHTRELAY 消息中的张量载荷类型。"""

    HIDDEN_STATE = 0
    KV_CACHE = 1
    EMBEDDING = 2


class CommunicationMode(enum.IntEnum):
    """握手期间协商的通信模式。"""

    LATENT = 0
    JSON = 1  # Proto 使用 JSON_MODE（保留字规避）；线路值相同

    def __str__(self) -> str:
        return self.name


class ProjectionMethod(enum.Enum):
    """Rosetta Stone 跨模型投影方法。"""

    VOCAB_MEDIATED = "vocab_mediated"
    VOCAB_OVERLAP = "vocab_overlap"


class DataType(enum.IntEnum):
    """支持的张量数据类型。

    值 4-5 为未来量化类型保留。解码器遇到未知值时必须拒绝该消息。
    """

    FLOAT32 = 0
    FLOAT16 = 1
    BFLOAT16 = 2
    INT8 = 3
    # 保留：FLOAT8 = 4, INT4 = 5


# DataType 枚举与字符串表示之间的映射
_DTYPE_TO_STR = {
    DataType.FLOAT32: "float32",
    DataType.FLOAT16: "float16",
    DataType.BFLOAT16: "bfloat16",
    DataType.INT8: "int8",
}

_STR_TO_DTYPE = {v: k for k, v in _DTYPE_TO_STR.items()}


# --- 数据类 ---


@dataclass
class THOUGHTRELAYHeader:
    """每条 THOUGHTRELAY 消息开头的固定大小头部。"""

    magic: bytes = MAGIC
    version: int = PROTOCOL_VERSION
    flags: int = 0
    payload_length: int = 0
    metadata_length: int = 0

    @property
    def compressed(self) -> bool:
        return bool(self.flags & FLAG_COMPRESSED)

    @compressed.setter
    def compressed(self, value: bool) -> None:
        if value:
            self.flags |= FLAG_COMPRESSED
        else:
            self.flags &= ~FLAG_COMPRESSED

    @property
    def has_map(self) -> bool:
        return bool(self.flags & FLAG_HAS_MAP)

    @property
    def is_kv_cache(self) -> bool:
        return bool(self.flags & FLAG_KV_CACHE)



@dataclass
class ModelIdentity:
    """握手期间交换的模型身份信息。"""

    model_family: str = ""
    model_id: str = ""
    model_hash: str = ""
    hidden_dim: int = 0
    num_layers: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    tokenizer_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "model_family": self.model_family,
            "model_id": self.model_id,
            "model_hash": self.model_hash,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
        }
        if self.tokenizer_hash:
            d["tokenizer_hash"] = self.tokenizer_hash
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelIdentity":
        return cls(
            model_family=d.get("model_family", ""),
            model_id=d.get("model_id", ""),
            model_hash=d.get("model_hash", ""),
            hidden_dim=d.get("hidden_dim", 0),
            num_layers=d.get("num_layers", 0),
            num_kv_heads=d.get("num_kv_heads", 0),
            head_dim=d.get("head_dim", 0),
            tokenizer_hash=d.get("tokenizer_hash", ""),
        )


@dataclass
class SessionInfo:
    """握手协商结果。"""

    session_id: str = ""
    mode: CommunicationMode = CommunicationMode.JSON
    local_identity: Optional[ModelIdentity] = None
    remote_identity: Optional[ModelIdentity] = None
    thoughtrelay_map_id: str = ""  # 非空表示通过 Rosetta Stone 进行跨模型传输
    resolution_path: str = ""  # 例如 "hash_match"、"structural_match"、"json_fallback"


@dataclass
class THOUGHTRELAYMetadata:
    """解码后的 THOUGHTRELAY 消息元数据。"""

    session_id: str = ""
    source_agent_id: str = ""
    target_agent_id: str = ""
    model_id: str = ""
    hidden_dim: int = 0
    num_layers: int = 0
    payload_type: PayloadType = PayloadType.HIDDEN_STATE
    dtype: DataType = DataType.FLOAT32
    tensor_shape: Tuple[int, ...] = ()
    mode: CommunicationMode = CommunicationMode.LATENT
    compression: Optional[str] = None
    thoughtrelay_map_id: str = ""
    extra: Dict[str, str] = field(default_factory=dict)



@dataclass
class THOUGHTRELAYMessage:
    """完整解码的 THOUGHTRELAY 消息：头部 + 元数据 + 载荷。"""

    header: THOUGHTRELAYHeader
    metadata: THOUGHTRELAYMetadata
    payload: bytes = b""
    raw_size: int = 0

    @property
    def embedding(self) -> np.ndarray:
        """向后兼容的载荷访问方式，以 numpy 数组返回。

        仅对 EMBEDDING 和 HIDDEN_STATE 载荷类型有效。
        """
        if not self.payload:
            return np.array([], dtype=np.float32)
        dtype_str = _DTYPE_TO_STR.get(self.metadata.dtype, "float32")
        dt = np.dtype(dtype_str).newbyteorder("<")
        arr = np.frombuffer(self.payload, dtype=dt)
        return arr.copy()
