"""THOUGHTRELAY KV-cache 序列化与反序列化。

处理 HuggingFace KV-cache 格式（旧版元组和 DynamicCache）
与扁平字节表示之间的转换，用于线路传输。

需要 torch —— 此模块使用延迟导入，因此核心 SDK 可以在不安装 torch 的情况下工作。
"""

import struct
from dataclasses import dataclass
from typing import Any, List, Tuple

from .errors import DecodeError


def _require_torch():
    """延迟导入 torch，如果不可用则抛出明确的错误。"""
    try:
        import torch
        return torch
    except ImportError:
        raise ImportError(
            "torch is required for KV-cache operations. Install with: pip install thoughtrelay[hf]"
        )


# KVCacheHeader 二进制格式：num_layers(I) + num_kv_heads(I) + head_dim(I) + seq_len(I) + dtype(B)
# 版本：这是 KV-cache 内部格式 v1。如果布局需要变更，
# 应在外部 protobuf Metadata 中添加 kv_format_version 字段（非破坏性变更），
# 而不是修改此头部（线路破坏性变更）。
_KV_HEADER_FMT = "<IIIIB"
_KV_HEADER_SIZE = struct.calcsize(_KV_HEADER_FMT)

# dtype 字节编码
_DTYPE_BYTE = {
    "float32": 0,
    "float16": 1,
    "bfloat16": 2,
}
_BYTE_DTYPE = {v: k for k, v in _DTYPE_BYTE.items()}


@dataclass
class KVCacheHeader:
    """描述序列化 KV-cache 形状的头部。"""

    num_layers: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    seq_len: int = 0
    dtype: str = "float16"

    def to_bytes(self) -> bytes:
        dtype_byte = _DTYPE_BYTE.get(self.dtype, 1)
        return struct.pack(
            _KV_HEADER_FMT,
            self.num_layers,
            self.num_kv_heads,
            self.head_dim,
            self.seq_len,
            dtype_byte,
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "KVCacheHeader":
        if len(data) < _KV_HEADER_SIZE:
            raise DecodeError(
                f"KVCacheHeader too short: {len(data)} bytes, need {_KV_HEADER_SIZE}"
            )
        num_layers, num_kv_heads, head_dim, seq_len, dtype_byte = struct.unpack(
            _KV_HEADER_FMT, data[:_KV_HEADER_SIZE]
        )
        dtype = _BYTE_DTYPE.get(dtype_byte, "float16")
        return cls(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            seq_len=seq_len,
            dtype=dtype,
        )

    @property
    def header_size(self) -> int:
        return _KV_HEADER_SIZE


def serialize_kv_cache(past_key_values: Any) -> Tuple[bytes, KVCacheHeader]:
    """将 HuggingFace KV-cache 序列化为字节。

    同时支持旧版元组格式和 DynamicCache。
    布局：头部 + [K_l0][V_l0][K_l1][V_l1]... 连续的小端字节。

    每个 K/V 张量的形状为 [batch=1, num_kv_heads, seq_len, head_dim]。

    参数:
        past_key_values: HuggingFace past_key_values（元组或 DynamicCache）。

    返回:
        (序列化字节, KVCacheHeader) 元组。
    """
    torch = _require_torch()

    # 如果需要，将 DynamicCache 转换为旧版格式
    layers = dynamic_cache_to_legacy(past_key_values)

    if not layers:
        raise ValueError("Empty KV-cache")

    # 从第一层提取形状信息
    k0, v0 = layers[0]
    # 形状：[batch, num_kv_heads, seq_len, head_dim]
    num_kv_heads = k0.shape[1]
    seq_len = k0.shape[2]
    head_dim = k0.shape[3]
    dtype_str = str(k0.dtype).replace("torch.", "")

    header = KVCacheHeader(
        num_layers=len(layers),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        dtype=dtype_str,
    )

    # 序列化所有 K/V 张量
    parts = [header.to_bytes()]
    for k, v in layers:
        # 去除 batch 维度，确保连续，移至 CPU
        k_flat = k.squeeze(0).contiguous().cpu()
        v_flat = v.squeeze(0).contiguous().cpu()
        # bfloat16 不被 numpy 支持 —— 视为 int16（相同的 2 字节布局）
        # 以获取原始字节而无需任何值转换
        if k_flat.dtype == torch.bfloat16:
            k_flat = k_flat.view(torch.int16)
            v_flat = v_flat.view(torch.int16)
        parts.append(k_flat.numpy().tobytes())
        parts.append(v_flat.numpy().tobytes())

    return b"".join(parts), header


def deserialize_kv_cache(
    data: bytes,
    device: str = "cpu",
) -> Tuple[Tuple[Tuple[Any, Any], ...], KVCacheHeader]:
    """将字节反序列化为 KV-cache 元组。

    参数:
        data: 序列化的 KV-cache 字节（包含头部）。
        device: 张量的目标设备。

    返回:
        (旧版元组格式的 past_key_values, KVCacheHeader) 元组。
    """
    torch = _require_torch()

    header = KVCacheHeader.from_bytes(data)
    offset = _KV_HEADER_SIZE

    import numpy as np

    # 计算每个 K 或 V 张量的字节大小
    tensor_elements = header.num_kv_heads * header.seq_len * header.head_dim
    bytes_per_element = _DTYPE_SIZES.get(header.dtype, 2)
    tensor_bytes = tensor_elements * bytes_per_element

    # 对于 bfloat16：通过 numpy 读取为 int16，然后在 torch 中视为 bfloat16
    is_bfloat16 = header.dtype == "bfloat16"
    np_dtype = np.int16 if is_bfloat16 else np.dtype(header.dtype)

    layers: List[Tuple[Any, Any]] = []
    for _ in range(header.num_layers):
        # 读取 K
        k_data = data[offset:offset + tensor_bytes]
        offset += tensor_bytes

        # 读取 V
        v_data = data[offset:offset + tensor_bytes]
        offset += tensor_bytes

        if len(k_data) < tensor_bytes or len(v_data) < tensor_bytes:
            raise DecodeError("KV-cache data truncated")

        k_np = np.frombuffer(k_data, dtype=np_dtype).reshape(
            header.num_kv_heads, header.seq_len, header.head_dim
        )
        v_np = np.frombuffer(v_data, dtype=np_dtype).reshape(
            header.num_kv_heads, header.seq_len, header.head_dim
        )

        k_tensor = torch.from_numpy(k_np.copy()).unsqueeze(0)
        v_tensor = torch.from_numpy(v_np.copy()).unsqueeze(0)

        if is_bfloat16:
            k_tensor = k_tensor.view(torch.bfloat16)
            v_tensor = v_tensor.view(torch.bfloat16)

        k_tensor = k_tensor.to(device=device)
        v_tensor = v_tensor.to(device=device)

        layers.append((k_tensor, v_tensor))

    return tuple(layers), header


def dynamic_cache_to_legacy(past_key_values: Any) -> List[Tuple[Any, Any]]:
    """将 DynamicCache 或旧版元组转换为 (K, V) 元组列表。

    参数:
        past_key_values: HuggingFace past_key_values。

    返回:
        每层的 (key_tensor, value_tensor) 列表。
    """
    # 检查 DynamicCache（transformers >= 4.36）
    try:
        from transformers.cache_utils import Cache
        if isinstance(past_key_values, Cache):
            # transformers >= 5.x：迭代产生 (key, value, ...) 元组
            # transformers 4.x：有 to_legacy_cache() 方法
            if hasattr(past_key_values, 'to_legacy_cache'):
                return list(past_key_values.to_legacy_cache())
            # 使用迭代：每层产生 (key, value, ...) 元组
            return [(layer[0], layer[1]) for layer in past_key_values]
    except ImportError:
        pass

    # 已经是 (K, V) 对的元组/列表
    if isinstance(past_key_values, (tuple, list)):
        return [(layer[0], layer[1]) for layer in past_key_values]

    raise TypeError(f"Unsupported KV-cache type: {type(past_key_values).__name__}")


def legacy_to_dynamic_cache(
    past_key_values: Tuple[Tuple[Any, Any], ...],
) -> Any:
    """将旧版元组 KV-cache 转换为 DynamicCache。

    参数:
        past_key_values: 每层的 (K, V) 元组。

    返回:
        DynamicCache 实例。

    异常:
        ImportError: 如果 transformers 不可用。
    """
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        raise ImportError(
            "transformers >= 4.36 required for DynamicCache. "
            "Install with: pip install thoughtrelay[hf]"
        )

    # transformers 4.x：from_legacy_cache 类方法
    if hasattr(DynamicCache, 'from_legacy_cache'):
        return DynamicCache.from_legacy_cache(past_key_values)

    # transformers >= 5.x：构造函数接受 (key, value) 元组的可迭代对象
    return DynamicCache(past_key_values)


_DTYPE_SIZES = {"float32": 4, "float16": 2, "bfloat16": 2}


def estimate_kv_cache_size(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    dtype: str = "float16",
) -> int:
    """估算 KV-cache 的字节大小，用于带宽规划。

    参数:
        num_layers: Transformer 层数。
        num_kv_heads: KV 注意力头数。
        head_dim: 每个注意力头的维度。
        seq_len: 序列长度（token 数量）。
        dtype: 数据类型字符串。

    返回:
        估算的字节大小。
    """
    bytes_per_element = _DTYPE_SIZES.get(dtype, 2)
    # 每层 2 个张量（K+V），每个形状为 [num_kv_heads, seq_len, head_dim]
    return 2 * num_layers * num_kv_heads * seq_len * head_dim * bytes_per_element
