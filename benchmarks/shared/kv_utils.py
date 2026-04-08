"""基准测试的 KV-cache 工具函数。"""

from typing import Any

import torch


def get_past_length(past_kv: Any) -> int:
    """从 past_key_values 获取序列长度（DynamicCache 或旧版元组格式）。"""
    if past_kv is None:
        return 0
    try:
        from transformers.cache_utils import Cache
        if isinstance(past_kv, Cache):
            return past_kv.get_seq_length()
    except ImportError:
        pass
    if isinstance(past_kv, (tuple, list)) and len(past_kv) > 0:
        first = past_kv[0]
        if isinstance(first, (tuple, list)) and len(first) > 0:
            return first[0].shape[-2]
    return 0


def slice_tensor(tensor: torch.Tensor, tokens_to_keep: int) -> torch.Tensor:
    """切片 KV 张量，仅保留最后 `tokens_to_keep` 个位置。"""
    if tokens_to_keep <= 0:
        return tensor[..., 0:0, :].contiguous()
    keep = min(tokens_to_keep, tensor.shape[-2])
    start = tensor.shape[-2] - keep
    return tensor[..., start:, :].contiguous()


def truncate_past(past_kv: Any, tokens_to_keep: int) -> Any:
    """截断 KV-cache，仅保留最后 `tokens_to_keep` 个 token。

    处理 DynamicCache（transformers v5 带 .layers API）和旧版
    元组嵌套格式。
    """
    if past_kv is None or tokens_to_keep <= 0:
        return None
    try:
        from transformers.cache_utils import DynamicCache
        if isinstance(past_kv, DynamicCache):
            new_cache = DynamicCache()
            for layer in past_kv.layers:
                k = slice_tensor(layer.keys, tokens_to_keep)
                v = slice_tensor(layer.values, tokens_to_keep)
                new_cache.update(k, v, len(new_cache.layers))
            return new_cache
    except ImportError:
        pass
    # 旧版元组嵌套格式
    trimmed_layers = []
    for layer in past_kv:
        if isinstance(layer, tuple):
            trimmed_layers.append(tuple(slice_tensor(t, tokens_to_keep) for t in layer))
        elif torch.is_tensor(layer):
            trimmed_layers.append(slice_tensor(layer, tokens_to_keep))
        else:
            trimmed_layers.append(layer)
    return tuple(trimmed_layers)
