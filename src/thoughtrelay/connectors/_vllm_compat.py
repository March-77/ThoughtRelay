"""集中化的 vLLM 导入和桩类。

所有 vLLM 导入路径集中在此处，以便 vLLM API 更改
导致的破坏在一个地方捕获，而不是分散在多个模块中。

FRAGILE(vllm): F7, F8 — vLLM 导入路径跨版本变化。
"""

import logging

logger = logging.getLogger(__name__)

# --- vLLM KV 连接器基类 ---

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: F401
        KVConnectorBase_V1,
        KVConnectorMetadata,
        KVConnectorRole,
    )

    HAS_VLLM = True

    # 运行时版本检查 — 模型插件使用 FlashAttentionMetadata
    # 和 set_forward_context API，在 vLLM 0.17-0.18 上验证。
    try:
        import vllm as _vllm_mod
        _vllm_ver = getattr(_vllm_mod, "__version__", "0.0.0")
        _major_minor = tuple(int(x) for x in _vllm_ver.split(".")[:2])
        if _major_minor < (0, 17):
            logger.warning(
                "vLLM %s detected; THOUGHTRELAY model plugin requires >= 0.17.0. "
                "FlashAttentionMetadata API may be incompatible.",
                _vllm_ver,
            )
        elif _major_minor >= (0, 19):
            logger.warning(
                "vLLM %s detected; THOUGHTRELAY model plugin is validated on 0.17-0.18 only. "
                "Newer versions may have breaking API changes.",
                _vllm_ver,
            )
    except Exception:
        pass

except ImportError:
    HAS_VLLM = False

    class KVConnectorRole:
        """无 vLLM 时的开发桩。"""

        SCHEDULER = 0
        WORKER = 1

    class KVConnectorBase_V1:
        """非 Linux 平台开发用桩基类。"""

        def __init__(self, **kwargs):
            pass

    class KVConnectorMetadata:
        """桩元数据类。"""

        pass


# --- vLLM 模型类 ---

try:
    from vllm.model_executor.models.registry import ModelRegistry  # noqa: F401

    HAS_VLLM_MODELS = True
except ImportError:
    HAS_VLLM_MODELS = False

    class ModelRegistry:
        """无 vLLM 时的开发桩。"""

        @staticmethod
        def register_model(name, cls):
            pass


try:
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM  # noqa: F401

    HAS_QWEN2 = True
except ImportError:
    HAS_QWEN2 = False
    Qwen2ForCausalLM = None  # type: ignore[assignment,misc]

try:
    from vllm.model_executor.models.llama import LlamaForCausalLM  # noqa: F401

    HAS_LLAMA = True
except ImportError:
    HAS_LLAMA = False
    LlamaForCausalLM = None  # type: ignore[assignment,misc]

try:
    from vllm.model_executor.models.mistral import MistralForCausalLM  # noqa: F401

    HAS_MISTRAL = True
except ImportError:
    HAS_MISTRAL = False
    MistralForCausalLM = None  # type: ignore[assignment,misc]

try:
    from vllm.model_executor.models.gemma import GemmaForCausalLM  # noqa: F401

    HAS_GEMMA = True
except ImportError:
    HAS_GEMMA = False
    GemmaForCausalLM = None  # type: ignore[assignment,misc]
