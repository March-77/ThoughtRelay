"""Rosetta Stone — THOUGHTRELAY 的跨模型隐层 projection。

校准并应用不同模型隐空间之间的线性映射，
实现跨模型架构的隐层通信。
"""

from .calibrate import THOUGHTRELAYMap, calibrate
from .project import apply_cross_model_projection, vocab_overlap_projection, vocabulary_mediated_projection
from .quality import TransferQualityConfig, TransferQualityResult, assess_transfer
from .registry import find_map, load_map, map_id, save_map
from .validate import ValidationConfig, ValidationResult, validate_projection

__all__ = [
    # 校准
    "THOUGHTRELAYMap",
    "calibrate",
    # Projection
    "apply_cross_model_projection",
    "vocab_overlap_projection",
    "vocabulary_mediated_projection",
    # 质量门控
    "TransferQualityConfig",
    "TransferQualityResult",
    "assess_transfer",
    # 注册表
    "save_map",
    "load_map",
    "find_map",
    "map_id",
    # 验证
    "ValidationConfig",
    "ValidationResult",
    "validate_projection",
]
