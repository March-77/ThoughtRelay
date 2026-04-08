"""在两个模型之间构建 Rosetta Stone projection 映射。

检测词汇表兼容性（共享 tokenizer 或 BPE 重叠），
并返回一个 THOUGHTRELAYMap 用于零样本跨模型 projection。
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..errors import RealignmentError
from ..types import ProjectionMethod
from .._torch_compat import require_torch as _require_torch

logger = logging.getLogger(__name__)


@dataclass
class THOUGHTRELAYMap:
    """两个模型之间的 vocab-mediated projection 映射。

    ``w_map`` 字段根据方法不同保存不同的数据：
      - VOCAB_MEDIATED：目标模型的输入嵌入权重 [vocab_size, D_tgt]。
      - VOCAB_OVERLAP：共享 token 的目标嵌入 [N_shared, D_tgt]。
    """

    source_model_id: str
    source_hash: str
    source_dim: int
    target_model_id: str
    target_hash: str
    target_dim: int
    w_map: Any           # torch.Tensor — 形状见类 docstring
    bias: Optional[Any]  # torch.Tensor [D_tgt] 或 None
    target_norm: Any     # torch.Tensor 标量
    method: ProjectionMethod  # 在 __post_init__ 中从 str 强制转换
    anchor_count: int
    validation_score: float
    # Vocab-overlap 字段（跨族 projection）
    src_indices: Optional[Any] = None   # LongTensor [N_shared] — 源 token ID
    tgt_indices: Optional[Any] = None   # LongTensor [N_shared] — 目标 token ID
    overlap_count: int = 0
    overlap_ratio: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.method, str):
            self.method = ProjectionMethod(self.method)


def _have_shared_vocab(source_tokenizer: Any, target_tokenizer: Any) -> bool:
    """检查两个 tokenizer 是否共享相同的词汇表。"""
    if not (hasattr(source_tokenizer, "get_vocab") and hasattr(target_tokenizer, "get_vocab")):
        return False
    src_vocab = source_tokenizer.get_vocab()
    tgt_vocab = target_tokenizer.get_vocab()
    return src_vocab == tgt_vocab


def _count_vocab_overlap(
    source_tokenizer: Any,
    target_tokenizer: Any,
    min_overlap: int = 100,
) -> int:
    """计算两个 tokenizer 之间的共享 token 数量（轻量级，无需 torch）。

    用于握手阶段快速判断 vocab overlap 是否可行，
    无需导入 torch 或构建张量。

    返回:
        共享 token 数量，若低于 min_overlap 则返回 0。
    """
    if not (hasattr(source_tokenizer, "get_vocab") and hasattr(target_tokenizer, "get_vocab")):
        return 0
    count = len(set(source_tokenizer.get_vocab()) & set(target_tokenizer.get_vocab()))
    return count if count >= min_overlap else 0


def _compute_vocab_overlap(
    source_tokenizer: Any,
    target_tokenizer: Any,
    min_overlap: int = 100,
) -> Any:
    """查找两个 tokenizer 之间的共享 token。

    返回按 token 字符串排序的 (src_indices, tgt_indices, shared_tokens)，
    若重叠数量低于 min_overlap 则返回 None。
    """
    import numpy as np

    if _count_vocab_overlap(source_tokenizer, target_tokenizer, min_overlap) == 0:
        return None

    src_vocab = source_tokenizer.get_vocab()
    tgt_vocab = target_tokenizer.get_vocab()

    shared_tokens = sorted(set(src_vocab) & set(tgt_vocab))
    src_ids = [src_vocab[t] for t in shared_tokens]
    tgt_ids = [tgt_vocab[t] for t in shared_tokens]

    return (
        np.array(src_ids, dtype=np.intp),
        np.array(tgt_ids, dtype=np.intp),
        shared_tokens,
    )


def _auto_save_map(thoughtrelay_map: THOUGHTRELAYMap) -> None:
    """将 THOUGHTRELAYMap 保存到注册表，失败时记录为警告。"""
    from .registry import save_map
    try:
        save_map(thoughtrelay_map)
        logger.info(
            "Auto-saved THOUGHTRELAYMap to registry: %s → %s",
            thoughtrelay_map.source_hash[:16], thoughtrelay_map.target_hash[:16],
        )
    except Exception:
        logger.warning("Failed to auto-save THOUGHTRELAYMap to registry", exc_info=True)


def calibrate(
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    device: Optional[str] = None,
    auto_save: bool = True,
) -> THOUGHTRELAYMap:
    """在两个模型之间构建 projection 映射。

    检测词汇表兼容性，并返回一个 THOUGHTRELAYMap 用于零样本
    跨模型 projection。支持两种方法：

    - **vocab_mediated**：当两个 tokenizer 共享相同词汇表时
      （同族模型，例如 Qwen 7B → Qwen 1.5B）。
    - **vocab_overlap**：当 tokenizer 共享 >=100 个 BPE token 时
      （跨族模型，例如 Qwen → Llama，约 85% 重叠）。

    参数:
        source_model: 源 HuggingFace 模型。
        target_model: 目标 HuggingFace 模型。
        source_tokenizer: 源模型的 tokenizer。
        target_tokenizer: 目标模型的 tokenizer。
        device: 计算设备。默认使用源模型的设备。
        auto_save: 若为 True，自动将 THOUGHTRELAYMap 保存到注册表
            (~/.thoughtrelay/maps/) 以便后续握手可以发现它。默认为 True。

    返回:
        包含 vocab-mediated 或 vocab-overlap projection 的 THOUGHTRELAYMap。

    异常:
        ValueError: 若模型之间没有兼容的 projection 路径
            （没有共享 tokenizer 且重叠 BPE token 不足 100 个）。
    """
    torch = _require_torch()
    from ..handshake import compute_model_hash, extract_model_identity
    from ..realign import compute_target_norm

    if device is None:
        device = str(next(source_model.parameters()).device)

    # 提取身份信息
    src_identity = extract_model_identity(source_model)
    tgt_identity = extract_model_identity(target_model)
    src_hash = compute_model_hash(source_model.config.to_dict())
    tgt_hash = compute_model_hash(target_model.config.to_dict())

    # 检查共享词汇表 → 即时的 vocab-mediated projection
    shared_vocab = _have_shared_vocab(source_tokenizer, target_tokenizer)

    if not shared_vocab:
        # 检查部分词汇表重叠 → vocab-overlap projection
        overlap_result = _compute_vocab_overlap(source_tokenizer, target_tokenizer)
        if overlap_result is None:
            raise ValueError(
                f"No projection path found between {src_identity.model_id} and "
                f"{tgt_identity.model_id}. Models must share a tokenizer or have "
                f">=100 overlapping BPE tokens for cross-model transfer."
            )

        src_idx_tensor, tgt_idx_tensor, shared_tokens = overlap_result
        src_vocab_size = len(source_tokenizer.get_vocab())
        tgt_vocab_size = len(target_tokenizer.get_vocab())
        overlap_ratio = len(shared_tokens) / min(src_vocab_size, tgt_vocab_size)

        # 预索引共享 token 的目标嵌入
        tgt_input_embeds = target_model.get_input_embeddings()
        if tgt_input_embeds is None or not hasattr(tgt_input_embeds, "weight"):
            raise RealignmentError(
                "Cannot get target input embeddings for vocab-overlap projection."
            )
        tgt_embed_full = tgt_input_embeds.weight.detach().to(torch.float32)
        w_map = tgt_embed_full[tgt_idx_tensor].cpu()  # [N_shared, D_tgt]

        target_norm = compute_target_norm(target_model, device=device)
        src_dim = source_model.config.hidden_size
        tgt_dim = target_model.config.hidden_size
        if src_dim is None or src_dim == 0:
            src_dim = getattr(source_model.config, "n_embd", 0)
        if tgt_dim is None or tgt_dim == 0:
            tgt_dim = getattr(target_model.config, "n_embd", 0)

        logger.info(
            "Vocab overlap: %d shared tokens (%.1f%% of smaller vocab), "
            "src_vocab=%d, tgt_vocab=%d",
            len(shared_tokens), overlap_ratio * 100,
            src_vocab_size, tgt_vocab_size,
        )

        thoughtrelay_map = THOUGHTRELAYMap(
            source_model_id=src_identity.model_id,
            source_hash=src_hash,
            source_dim=src_dim,
            target_model_id=tgt_identity.model_id,
            target_hash=tgt_hash,
            target_dim=tgt_dim,
            w_map=w_map,
            bias=None,
            target_norm=target_norm.cpu(),
            method=ProjectionMethod.VOCAB_OVERLAP,
            anchor_count=0,
            validation_score=overlap_ratio,
            src_indices=src_idx_tensor,
            tgt_indices=tgt_idx_tensor,
            overlap_count=len(shared_tokens),
            overlap_ratio=overlap_ratio,
        )
        if auto_save:
            _auto_save_map(thoughtrelay_map)
        return thoughtrelay_map

    # 共享词汇表 → vocab-mediated projection
    tgt_input_embeds = target_model.get_input_embeddings()
    if tgt_input_embeds is None or not hasattr(tgt_input_embeds, "weight"):
        raise RealignmentError(
            "Cannot get target input embeddings for vocab-mediated projection."
        )
    w_map = tgt_input_embeds.weight.detach().to(torch.float32).cpu()
    target_norm = compute_target_norm(target_model, device=device)

    src_dim = source_model.config.hidden_size
    tgt_dim = target_model.config.hidden_size
    if src_dim is None or src_dim == 0:
        src_dim = getattr(source_model.config, "n_embd", 0)
    if tgt_dim is None or tgt_dim == 0:
        tgt_dim = getattr(target_model.config, "n_embd", 0)

    thoughtrelay_map = THOUGHTRELAYMap(
        source_model_id=src_identity.model_id,
        source_hash=src_hash,
        source_dim=src_dim,
        target_model_id=tgt_identity.model_id,
        target_hash=tgt_hash,
        target_dim=tgt_dim,
        w_map=w_map,
        bias=None,
        target_norm=target_norm.cpu(),
        method=ProjectionMethod.VOCAB_MEDIATED,
        anchor_count=0,
        validation_score=1.0,
    )
    if auto_save:
        _auto_save_map(thoughtrelay_map)
    return thoughtrelay_map


def calibrate_from_weights(
    source_model_id: str,
    source_config_dict: Dict[str, Any],
    target_model_id: str,
    target_config_dict: Dict[str, Any],
    target_embed_weight: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    auto_save: bool = True,
) -> THOUGHTRELAYMap:
    """从原始权重张量创建 THOUGHTRELAYMap，无需完整加载模型。

    用于 vLLM 模型插件，源模型权重已在引擎中加载，
    目标模型嵌入权重从 safetensors 单独加载。
    支持 vocab-mediated（相同 tokenizer）和
    vocab-overlap（不同 tokenizer 但有共享 token）方法。

    参数:
        source_model_id: 源模型 HuggingFace ID。
        source_config_dict: 源模型配置字典。
        target_model_id: 目标模型 HuggingFace ID。
        target_config_dict: 目标模型配置字典。
        target_embed_weight: 目标模型的 embed_tokens 权重 [vocab, D_tgt]。
        source_tokenizer: 源模型的 tokenizer。
        target_tokenizer: 目标模型的 tokenizer。
        auto_save: 若为 True，将 THOUGHTRELAYMap 保存到注册表。

    返回:
        用于跨模型 projection 的 THOUGHTRELAYMap。
    """
    torch = _require_torch()
    from ..handshake import compute_model_hash

    src_hash = compute_model_hash(source_config_dict)
    tgt_hash = compute_model_hash(target_config_dict)

    src_dim = source_config_dict.get("hidden_size", 0) or source_config_dict.get("n_embd", 0)
    tgt_dim = target_config_dict.get("hidden_size", 0) or target_config_dict.get("n_embd", 0)

    if src_dim <= 0 or tgt_dim <= 0:
        raise ValueError(
            f"Invalid hidden dimensions: source={src_dim}, target={tgt_dim}. "
            "Config dicts must contain 'hidden_size' or 'n_embd'."
        )

    # 直接从嵌入权重计算 target norm
    embed_f32 = target_embed_weight.detach().to(dtype=torch.float32)
    target_norm = embed_f32.norm(dim=1).mean().detach()

    if torch.isnan(target_norm) or target_norm.item() <= 0:
        raise ValueError(
            f"Invalid target_norm ({target_norm.item():.4f}). "
            "Check target_embed_weight for NaN or all-zero rows."
        )

    # 根据 tokenizer 兼容性确定 projection 方法
    shared_vocab = _have_shared_vocab(source_tokenizer, target_tokenizer)

    if shared_vocab:
        thoughtrelay_map = THOUGHTRELAYMap(
            source_model_id=source_model_id,
            source_hash=src_hash,
            source_dim=src_dim,
            target_model_id=target_model_id,
            target_hash=tgt_hash,
            target_dim=tgt_dim,
            w_map=embed_f32.cpu(),
            bias=None,
            target_norm=target_norm.cpu(),
            method=ProjectionMethod.VOCAB_MEDIATED,
            anchor_count=0,
            validation_score=1.0,
        )
    else:
        overlap_result = _compute_vocab_overlap(source_tokenizer, target_tokenizer)
        if overlap_result is None:
            raise ValueError(
                "Insufficient vocabulary overlap (< 100 shared tokens) "
                "between source and target tokenizers."
            )
        src_idx, tgt_idx, shared_tokens = overlap_result
        src_vocab_size = len(source_tokenizer.get_vocab())
        tgt_vocab_size = len(target_tokenizer.get_vocab())
        overlap_ratio = len(shared_tokens) / min(src_vocab_size, tgt_vocab_size)

        w_map = embed_f32[tgt_idx].cpu()

        logger.info(
            "calibrate_from_weights: vocab overlap %d tokens (%.1f%%)",
            len(shared_tokens), overlap_ratio * 100,
        )

        thoughtrelay_map = THOUGHTRELAYMap(
            source_model_id=source_model_id,
            source_hash=src_hash,
            source_dim=src_dim,
            target_model_id=target_model_id,
            target_hash=tgt_hash,
            target_dim=tgt_dim,
            w_map=w_map,
            bias=None,
            target_norm=target_norm.cpu(),
            method=ProjectionMethod.VOCAB_OVERLAP,
            anchor_count=0,
            validation_score=overlap_ratio,
            src_indices=src_idx,
            tgt_indices=tgt_idx,
            overlap_count=len(shared_tokens),
            overlap_ratio=overlap_ratio,
        )

    if auto_save:
        _auto_save_map(thoughtrelay_map)
    return thoughtrelay_map
