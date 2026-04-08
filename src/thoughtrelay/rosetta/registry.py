"""Rosetta Stone 映射文件存储和注册表。

管理磁盘上的 .thoughtrelay-map 文件 — 保存、加载和查找
通过配置哈希标识的模型对的 projection 映射。
"""

import os
from pathlib import Path
from typing import Optional

from .._torch_compat import require_torch as _require_torch
from .calibrate import THOUGHTRELAYMap


_MAP_DIR = Path(os.environ.get("THOUGHTRELAY_CACHE_DIR", str(Path.home() / ".thoughtrelay"))) / "maps"


def _map_filename(source_hash: str, target_hash: str) -> str:
    """为模型对生成确定性文件名。"""
    return f"{source_hash[:16]}_{target_hash[:16]}.pt"


def save_map(thoughtrelay_map: THOUGHTRELAYMap, map_dir: Optional[Path] = None) -> Path:
    """将 THOUGHTRELAYMap 保存到磁盘。

    参数:
        thoughtrelay_map: 已校准的 projection 映射。
        map_dir: 覆盖目录。默认为 ~/.thoughtrelay/maps/。

    返回:
        保存文件的路径。
    """
    torch = _require_torch()

    save_dir = map_dir or _MAP_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    filename = _map_filename(thoughtrelay_map.source_hash, thoughtrelay_map.target_hash)
    path = save_dir / filename

    def _to_torch(x):
        """转换为 CPU torch 张量以兼容 torch.save。"""
        if x is None:
            return None
        if hasattr(x, "cpu"):
            return x.cpu()
        # numpy 数组 → torch 张量（torch.load 拒绝原始 numpy）
        import numpy as np
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x)
        return x

    data = {
        "source_model_id": thoughtrelay_map.source_model_id,
        "source_hash": thoughtrelay_map.source_hash,
        "source_dim": thoughtrelay_map.source_dim,
        "target_model_id": thoughtrelay_map.target_model_id,
        "target_hash": thoughtrelay_map.target_hash,
        "target_dim": thoughtrelay_map.target_dim,
        "w_map": _to_torch(thoughtrelay_map.w_map),
        "bias": _to_torch(thoughtrelay_map.bias),
        "target_norm": _to_torch(thoughtrelay_map.target_norm),
        "method": thoughtrelay_map.method.value,  # 将枚举序列化为字符串
        "anchor_count": thoughtrelay_map.anchor_count,
        "validation_score": thoughtrelay_map.validation_score,
        "src_indices": _to_torch(thoughtrelay_map.src_indices),
        "tgt_indices": _to_torch(thoughtrelay_map.tgt_indices),
        "overlap_count": thoughtrelay_map.overlap_count,
        "overlap_ratio": thoughtrelay_map.overlap_ratio,
    }
    torch.save(data, path)
    return path


def load_map(
    source_hash: str,
    target_hash: str,
    device: str = "cpu",
    map_dir: Optional[Path] = None,
) -> Optional[THOUGHTRELAYMap]:
    """从磁盘加载 THOUGHTRELAYMap。

    参数:
        source_hash: 源模型配置哈希。
        target_hash: 目标模型配置哈希。
        device: 将张量加载到的设备。
        map_dir: 覆盖目录。默认为 ~/.thoughtrelay/maps/。

    返回:
        THOUGHTRELAYMap，若未找到则返回 None。
    """
    torch = _require_torch()

    path = find_map(source_hash, target_hash, map_dir=map_dir)
    if path is None:
        return None

    data = torch.load(path, map_location=device, weights_only=True)
    return THOUGHTRELAYMap(
        source_model_id=data["source_model_id"],
        source_hash=data["source_hash"],
        source_dim=data["source_dim"],
        target_model_id=data["target_model_id"],
        target_hash=data["target_hash"],
        target_dim=data["target_dim"],
        w_map=data["w_map"],
        bias=data["bias"],
        target_norm=data["target_norm"],
        method=data["method"],
        anchor_count=data["anchor_count"],
        validation_score=data["validation_score"],
        src_indices=data.get("src_indices"),
        tgt_indices=data.get("tgt_indices"),
        overlap_count=data.get("overlap_count", 0),
        overlap_ratio=data.get("overlap_ratio", 0.0),
    )


def find_map(
    source_hash: str,
    target_hash: str,
    map_dir: Optional[Path] = None,
) -> Optional[Path]:
    """检查该模型对的映射文件是否存在。

    参数:
        source_hash: 源模型配置哈希。
        target_hash: 目标模型配置哈希。
        map_dir: 覆盖目录。默认为 ~/.thoughtrelay/maps/。

    返回:
        映射文件路径，若未找到则返回 None。
    """
    search_dir = map_dir or _MAP_DIR
    filename = _map_filename(source_hash, target_hash)
    path = search_dir / filename
    return path if path.exists() else None


def map_id(source_hash: str, target_hash: str) -> str:
    """计算模型对的映射 ID 字符串。

    这是存储在 SessionInfo.thoughtrelay_map_id 和
    THOUGHTRELAYMetadata.thoughtrelay_map_id 中的值。
    """
    return f"{source_hash[:16]}_{target_hash[:16]}"
