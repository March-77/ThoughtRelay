"""THOUGHTRELAY 引擎连接器，用于模型推理后端。"""

from .base import EngineConnector

__all__ = [
    "EngineConnector",
    "HuggingFaceConnector",
    "VLLMConnector",
    "LlamaCppConnector",
    "OllamaConnector",
]

# 延迟导入，避免在模块级别引入重量级依赖
def __getattr__(name: str):
    if name == "HuggingFaceConnector":
        from .huggingface import HuggingFaceConnector
        return HuggingFaceConnector
    if name == "VLLMConnector":
        from .vllm import VLLMConnector
        return VLLMConnector
    if name == "LlamaCppConnector":
        from .llamacpp import LlamaCppConnector
        return LlamaCppConnector
    if name == "OllamaConnector":
        from .ollama import OllamaConnector
        return OllamaConnector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
