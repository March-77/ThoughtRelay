"""llama.cpp 嵌入权重提取的 ctypes 包装器。

为量化模型上的跨模型 Rosetta Stone 投影
提供 GGUF 权重反量化。

需要: ``pip install thoughtrelay[llamacpp]``（安装 llama-cpp-python, gguf）
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

try:
    import llama_cpp  # noqa: F401

    HAS_LLAMACPP = True
except ImportError:
    HAS_LLAMACPP = False


def extract_gguf_embedding_weights(model_path: str) -> Any:
    """从 GGUF 文件提取并反量化 embed_tokens 权重。

    从 GGUF 文件中读取 ``token_embd.weight`` 张量，
    返回 float32 numpy 数组，形状为 ``[vocab_size, n_embd]``。

    通过 gguf 包的内置反量化支持所有量化格式。

    参数:
        model_path: GGUF 模型文件路径。

    返回:
        float32 numpy 数组 [vocab_size, n_embd]。
    """
    import numpy as np

    try:
        from gguf import GGUFReader
        from gguf.quants import dequantize as gguf_dequantize
    except ImportError:
        raise ImportError(
            "GGUF weight extraction requires the gguf package. "
            "Install with: pip install gguf"
        )

    reader = GGUFReader(model_path)

    # 通过迭代张量查找 token_embd.weight（get_tensor 接受整数索引）
    tensor = None
    for t in reader.tensors:
        if t.name == "token_embd.weight":
            tensor = t
            break

    if tensor is None:
        available = [t.name for t in reader.tensors[:10]]
        raise ValueError(
            f"token_embd.weight not found in {model_path}. "
            f"Available tensors (first 10): {available}"
        )

    # 反量化：tensor.data 是 Q4/Q6/Q8 等的原始量化字节。
    # gguf.quants.dequantize 正确处理所有量化格式。
    data = gguf_dequantize(tensor.data, tensor.tensor_type).astype(np.float32).flatten()

    # 从 GGUF 元数据推断形状（比 tensor.shape 更可靠，
    # tensor.shape 可能反映量化块布局而非逻辑维度）。
    # 搜索所有字段中的 embedding_length — 模型无关，
    # 适用于任何架构（llama、qwen2、gemma、mistral、phi 等）
    n_embd_val = None
    for field_key in reader.fields:
        if field_key.endswith(".embedding_length"):
            field = reader.get_field(field_key)
            if field is not None:
                val = field.parts[-1]
                n_embd_val = int(val.item() if hasattr(val, "item") else val)
                break

    if n_embd_val is None:
        # 最后的手段：使用 tensor.shape
        shape = tuple(tensor.shape)
        if len(shape) == 2:
            n_embd_val = min(shape)  # 较小维度是 n_embd
        else:
            raise ValueError(
                f"Cannot determine n_embd from {model_path}. "
                f"tensor.shape={tuple(tensor.shape)}, data.size={data.size}"
            )

    n_vocab_val = data.size // n_embd_val
    if n_vocab_val * n_embd_val != data.size:
        raise ValueError(
            f"Data size {data.size} not divisible by n_embd={n_embd_val}"
        )

    result = data.reshape(n_vocab_val, n_embd_val)

    # 完整性检查：反量化后的嵌入范数应该在合理范围内
    mean_norm = float(np.linalg.norm(result, axis=1).mean())
    if mean_norm > 100:
        logger.warning(
            "Dequantized embedding norms look high (mean=%.1f). "
            "Expected ~0.5-2.0 for most models.",
            mean_norm,
        )

    return result
