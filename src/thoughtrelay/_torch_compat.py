"""共享的 torch 兼容性工具。

集中管理运行时依赖 torch 的模块所使用的懒加载 import 模式，
使 torch 在导入时保持可选。
"""

from .errors import RealignmentError


def require_torch():
    """导入并返回 torch 模块，或在未安装时抛出清晰的错误。

    返回:
        torch 模块。

    异常:
        RealignmentError: 如果 torch 未安装。
    """
    try:
        import torch
        return torch
    except ImportError:
        raise RealignmentError(
            "torch is required for this operation. "
            "Install with: pip install thoughtrelay[hf]"
        )
