"""THOUGHTRELAY 编码工具函数。"""

import json
from typing import Any, Dict, Optional

import numpy as np


def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    """将 numpy 嵌入向量转换为原始小端字节。"""
    arr = np.ascontiguousarray(embedding)
    # 强制小端序以匹配 THOUGHTRELAY 线路格式规范。
    # 在小端系统（x86、大多数 ARM、所有 CUDA GPU）上此操作为空操作。
    import sys
    if arr.dtype.byteorder == ">" or (arr.dtype.byteorder == "=" and sys.byteorder == "big"):
        arr = arr.astype(arr.dtype.newbyteorder("<"))
    return arr.tobytes()


def embedding_to_json(embedding: np.ndarray, metadata: Optional[Dict[str, Any]] = None) -> bytes:
    """将嵌入向量序列化为 JSON（用于基准比较）。"""
    payload: Dict[str, Any] = {"embedding": embedding.tolist()}
    if metadata:
        payload["metadata"] = metadata
    return json.dumps(payload).encode("utf-8")
