"""THOUGHTRELAY 协议错误定义。"""

from typing import Optional


class THOUGHTRELAYError(Exception):
    """所有 THOUGHTRELAY 操作的基础异常类。"""


class ConfigurationError(THOUGHTRELAYError):
    """THOUGHTRELAY 函数的配置或参数无效时抛出。"""


class InvalidMagicError(THOUGHTRELAYError):
    """魔数字节不匹配 0x4156 时抛出。"""

    def __init__(self, got: bytes):
        self.got = got
        super().__init__(f"Invalid magic bytes: expected 0x4156, got {got.hex()}")


class UnsupportedVersionError(THOUGHTRELAYError):
    """协议版本不受支持时抛出。"""

    def __init__(self, version: int):
        self.version = version
        super().__init__(f"Unsupported protocol version: {version}")


class DecodeError(THOUGHTRELAYError):
    """消息无法解码时抛出。"""


class TransportError(THOUGHTRELAYError):
    """传输层故障时抛出（HTTP 错误、超时等）。"""

    def __init__(self, message: str, status_code: Optional[int] = None):
        self.status_code = status_code
        super().__init__(message)


class HandshakeError(THOUGHTRELAYError):
    """握手协商失败时抛出。"""


class SessionError(THOUGHTRELAYError):
    """会话相关故障时抛出。"""


class SessionExpiredError(SessionError):
    """会话已过期时抛出。"""

    def __init__(self, session_id: str):
        self.session_id = session_id
        super().__init__(f"Session expired: {session_id}")


class ShapeMismatchError(THOUGHTRELAYError):
    """张量形状与预期不匹配时抛出。"""

    def __init__(self, expected: tuple, got: tuple):
        self.expected = expected
        self.got = got
        super().__init__(f"Shape mismatch: expected {expected}, got {got}")


class ProjectionError(THOUGHTRELAYError):
    """跨模型投影或重新对齐失败时抛出。"""


# 已废弃的别名 —— 请使用 ProjectionError
RealignmentError = ProjectionError



class IncompatibleModelsError(HandshakeError):
    """模型不兼容无法进行 LATENT 通信时抛出。"""


class EngineNotAvailableError(THOUGHTRELAYError):
    """所需引擎后端不可用时抛出。"""

    def __init__(self, engine: str):
        self.engine = engine
        super().__init__(f"Engine not available: {engine}")
