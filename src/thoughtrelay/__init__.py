"""THOUGHTRELAY — Agent Vector Protocol Python SDK.

Start here:
    >>> import thoughtrelay
    >>> from thoughtrelay import OllamaConnector
    >>> conn = OllamaConnector.from_ollama("qwen2.5:7b")
    >>> context = thoughtrelay.think("Analyze this", model=conn)
    >>> answer = thoughtrelay.generate("Solve it", model=conn, context=context)

With a HuggingFace model name (auto-creates connector):
    >>> context = thoughtrelay.think("Analyze this", model="Qwen/Qwen2.5-7B-Instruct")
    >>> answer = thoughtrelay.generate("Solve it", model="Qwen/Qwen2.5-7B-Instruct",
    ...                        context=context)

For direct connector access:
    >>> connector = thoughtrelay.HuggingFaceConnector.from_pretrained("Qwen/...")
    >>> context = connector.think("...", steps=20)
    >>> answer = connector.generate("...", context=context)
"""

# --- 简易 API（从这里开始） ---
from .easy import generate, think
from .context_store import ContextStore
from .results import GenerateResult, InspectResult, ThinkResult

# --- 协议层 ---
from .codec import decode, encode
from .codec import encode_kv_cache  # noqa: F401
from .compression import compress, decompress  # noqa: F401
from .handshake import CompatibilityResolver, extract_model_identity
from .handshake import HelloMessage, compute_model_hash, compute_tokenizer_hash  # noqa: F401
from .session import Session, SessionManager  # noqa: F401
from .fallback import JSONMessage  # noqa: F401

# --- 类型 ---
from .types import (
    THOUGHTRELAYMessage,
    THOUGHTRELAYMetadata,
    CommunicationMode,
    CompressionLevel,
    ModelIdentity,
)
from .types import THOUGHTRELAYHeader, DataType, PayloadType, ProjectionMethod, SessionInfo  # noqa: F401

# --- 异常 ---
from .errors import THOUGHTRELAYError, ConfigurationError, DecodeError, HandshakeError, IncompatibleModelsError
from .errors import (  # noqa: F401
    EngineNotAvailableError,
    ProjectionError,
    InvalidMagicError,
    RealignmentError,
    SessionError,
    SessionExpiredError,
    ShapeMismatchError,
    TransportError,
    UnsupportedVersionError,
)

# --- 线路格式常量（可导入，但不列入 __all__） ---
from .types import (  # noqa: F401
    THOUGHTRELAY_VERSION_HEADER,
    THOUGHTRELAY_VERSION_STRING,
    CONTENT_TYPE,
    FLAG_COMPRESSED,
    FLAG_HAS_MAP,

    FLAG_KV_CACHE,
    HEADER_SIZE,
    MAGIC,
    PROTOCOL_VERSION,
)

from .version import __version__

# Rosetta Stone（跨模型投影）—— 延迟加载，因为需要 torch。
_ROSETTA_NAMES = {
    "THOUGHTRELAYMap",
    "calibrate",
    "apply_cross_model_projection",
    "vocabulary_mediated_projection",
    "vocab_overlap_projection",
    "save_map",
    "load_map",
    "find_map",
    "map_id",
    "ValidationConfig",
    "ValidationResult",
    "validate_projection",
    "TransferQualityConfig",
    "TransferQualityResult",
    "assess_transfer",
}

# 传输类延迟加载，因为 httpx 是可选依赖。
# 访问 thoughtrelay.THOUGHTRELAYClient / thoughtrelay.create_app 时会在首次
# 使用时导入；如果缺少 httpx 则抛出 ImportError 并附带安装提示。
_TRANSPORT_NAMES = {"THOUGHTRELAYClient", "create_app"}

# 需要延迟加载的简易 API 辅助函数
_EASY_NAMES = {"clear_cache", "inspect", "ModelSpec"}

# 指标类 —— 延迟加载以避免无条件导入
_METRICS_NAMES = {
    "ThinkMetrics",
    "GenerateMetrics", "TransferDiagnostics", "DebugConfig",
}


def __getattr__(name: str):
    if name in _TRANSPORT_NAMES:
        from . import transport as _transport
        return getattr(_transport, name)
    if name in _ROSETTA_NAMES:
        from . import rosetta as _rosetta
        return getattr(_rosetta, name)
    if name == "THOUGHTRELAYContext":
        from .context import THOUGHTRELAYContext
        return THOUGHTRELAYContext
    if name == "HuggingFaceConnector":
        from .connectors.huggingface import HuggingFaceConnector
        return HuggingFaceConnector
    if name == "VLLMConnector":
        from .connectors.vllm import VLLMConnector
        return VLLMConnector
    if name == "LlamaCppConnector":
        from .connectors.llamacpp import LlamaCppConnector
        return LlamaCppConnector
    if name == "OllamaConnector":
        from .connectors.ollama import OllamaConnector
        return OllamaConnector
    if name == "EngineConnector":
        from .connectors.base import EngineConnector
        return EngineConnector
    if name in _EASY_NAMES:
        from . import easy as _easy
        return getattr(_easy, name)
    if name in _METRICS_NAMES:
        from . import metrics as _metrics
        return getattr(_metrics, name)
    raise AttributeError(f"module 'thoughtrelay' has no attribute {name}")


__all__ = [
    # 简易 API（从这里开始）
    "think",
    "generate",
    "inspect",
    "clear_cache",
    "ModelSpec",
    "ContextStore",
    "ThinkResult",
    "GenerateResult",
    "InspectResult",
    # 可观测性（延迟加载 — 仅依赖标准库）
    "ThinkMetrics",
    "GenerateMetrics",
    "TransferDiagnostics",
    "DebugConfig",
    # 连接器（延迟加载 — 需要 torch/transformers/vllm/llama-cpp-python）
    "EngineConnector",
    "HuggingFaceConnector",
    "VLLMConnector",
    "LlamaCppConnector",
    "OllamaConnector",
    "THOUGHTRELAYContext",
    # 协议
    "encode",
    "decode",
    "CompatibilityResolver",
    "extract_model_identity",
    "SessionManager",
    # 类型
    "ModelIdentity",
    "CommunicationMode",
    "CompressionLevel",
    "THOUGHTRELAYMessage",
    "THOUGHTRELAYMetadata",
    # 传输（延迟加载 — 需要 httpx）
    "THOUGHTRELAYClient",
    "create_app",
    # 跨模型 / Rosetta Stone（延迟加载 — 需要 torch）
    "THOUGHTRELAYMap",
    "calibrate",
    "vocabulary_mediated_projection",
    "vocab_overlap_projection",
    "apply_cross_model_projection",
    "save_map",
    "load_map",
    "find_map",
    "map_id",
    "ValidationConfig",
    "ValidationResult",
    "validate_projection",
    "TransferQualityConfig",
    "TransferQualityResult",
    "assess_transfer",
    # 异常
    "THOUGHTRELAYError",
    "ConfigurationError",
    "IncompatibleModelsError",
    "DecodeError",
    "HandshakeError",
    # 版本
    "__version__",
]
