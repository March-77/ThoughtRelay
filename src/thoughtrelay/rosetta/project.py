"""通过 Rosetta Stone 映射实现运行时跨模型 projection。

使用 vocab-mediated 或 vocab-overlap projection，
将源模型的隐状态 projection 到目标模型的嵌入空间。

所有 projection 数学运算使用 numpy — 无 torch 依赖。函数接受
torch 张量或 numpy 数组作为输入（通过 _to_numpy 自动转换）。
"""

import numpy as np
from typing import Any, Dict, Optional, Tuple, Union


def _to_numpy(x: Any) -> np.ndarray:
    """将 torch.Tensor 或 numpy 数组转换为 numpy float32。"""
    if hasattr(x, "detach"):  # torch.Tensor
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _to_numpy_idx(x: Any) -> np.ndarray:
    """将索引张量/数组转换为 numpy 整数数组。"""
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _to_scalar(x: Any) -> float:
    """从 torch 标量张量中提取 float，或直接传递。"""
    if hasattr(x, "item"):
        return float(x.item())
    return float(x)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定的 softmax。"""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def apply_cross_model_projection(
    hidden_state: Any,
    w_map: Any,
    target_norm: Any,
    bias: Optional[Any] = None,
) -> np.ndarray:
    """将隐状态从源模型空间 projection 到目标模型空间。

    数学：h_target = h @ W_map + bias，然后归一化到 target_norm。

    参数:
        hidden_state: 形状为 [..., D_src] 的类数组对象。
        w_map: 形状为 [D_src, D_tgt] 的 projection 矩阵。
        target_norm: 来自目标模型嵌入的标量目标范数。
        bias: 可选的偏置向量，形状为 [D_tgt]。

    返回:
        归一化到 target_norm 的 projection 结果 numpy 数组，形状为 [..., D_tgt]。
    """
    h = _to_numpy(hidden_state)
    w = _to_numpy(w_map)
    tn = _to_scalar(target_norm)

    projected = h @ w

    if bias is not None:
        projected = projected + _to_numpy(bias)

    # 归一化到目标嵌入范数
    norm = np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-6)
    projected = projected * (tn / norm)

    return projected


def vocab_overlap_projection(
    hidden_state: Any,
    source_lm_head_weight: Any,
    shared_target_embed_weight: Any,
    src_indices: Any,
    temperature: float = 1.0,
    target_norm: Optional[Any] = None,
    return_metrics: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """通过重叠词汇 token 将隐状态跨模型 projection。

    vocabulary_mediated_projection() 的跨族变体。不要求
    相同的 tokenizer，而是查找不同 tokenizer 之间的共享 token，
    仅通过重叠部分进行 projection：
      1. hidden @ W_src[shared].T → 共享 logits [N_shared]
      2. softmax(shared_logits/T) → 重新归一化的概率
      3. probs @ W_tgt_shared → 目标嵌入 [D_tgt]

    参数:
        hidden_state: 形状为 [..., D_src] 的类数组对象。
        source_lm_head_weight: 源模型的输出头 [vocab_size_src, D_src]。
        shared_target_embed_weight: 共享 token 的目标嵌入 [N_shared, D_tgt]。
        src_indices: 索引数组 [N_shared] — 共享 token 的源 token ID。
        temperature: Softmax 温度。越低越尖锐（接近 argmax）。
        target_norm: 可选标量 — 目标模型输入嵌入的平均 L2 范数。
            若提供，输出将 L2 归一化到该值。
        return_metrics: 若为 True，返回 (projected, metrics_dict)。

    返回:
        形状为 [..., D_tgt] 的 projection 结果 numpy 数组。若 return_metrics=True，
        返回 (projected, {"entropy": ..., "max_prob": ...})。
    """
    if temperature <= 0:
        raise ValueError(
            f"temperature must be positive, got {temperature}. "
            "Use a small value like 0.01 for near-argmax behavior."
        )

    h = _to_numpy(hidden_state)
    w_src = _to_numpy(source_lm_head_weight)
    w_tgt = _to_numpy(shared_target_embed_weight)
    idx = _to_numpy_idx(src_indices)

    # 预索引源权重到共享 token，然后矩阵乘法
    w_src_shared = w_src[idx]  # [N_shared, D_src]
    shared_logits = h @ w_src_shared.T  # [..., N_shared]

    # 在共享 token 上进行重新归一化的 softmax
    probs = _softmax(shared_logits / temperature)

    metrics = None
    if return_metrics:
        log_probs = np.log(np.maximum(probs, 1e-12))
        entropy = -(probs * log_probs).sum(axis=-1)
        max_prob = probs.max(axis=-1)
        # Top-k 差距
        if probs.shape[-1] >= 2:
            top2_idx = np.argpartition(probs, -2, axis=-1)[..., -2:]
            top2_vals = np.take_along_axis(probs, top2_idx, axis=-1)
            top1 = top2_vals.max(axis=-1)
            top2 = top2_vals.min(axis=-1)
        else:
            top1 = max_prob
            top2 = np.zeros_like(top1)
        logit_gap = top1 - top2
        h_norm = np.linalg.norm(h, axis=-1)
        metrics = {
            "entropy": entropy,
            "max_prob": max_prob,
            "logit_gap": logit_gap,
            "hidden_state_norm": h_norm,
        }

    # probs @ W_tgt_shared → 目标嵌入 [..., D_tgt]
    projected = probs @ w_tgt

    # 归一化到目标嵌入范数
    if target_norm is not None:
        tn = _to_scalar(target_norm)
        pnorm = np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-6)
        projected = projected * (tn / pnorm)

    if return_metrics:
        # 与最近目标 token 嵌入的余弦相似度
        proj_norm = np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-6)
        proj_normalized = projected / proj_norm
        tgt_norm_arr = np.maximum(np.linalg.norm(w_tgt, axis=-1, keepdims=True), 1e-6)
        tgt_normalized = w_tgt / tgt_norm_arr
        cos_sims = proj_normalized @ tgt_normalized.T  # [..., N_shared]
        metrics["nearest_cos_sim"] = cos_sims.max(axis=-1)
        return projected, metrics

    return projected


def vocabulary_mediated_projection(
    hidden_state: Any,
    source_lm_head_weight: Any,
    target_embed_weight: Any,
    temperature: float = 1.0,
    target_norm: Optional[Any] = None,
    return_metrics: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """通过共享词汇表将隐状态跨模型 projection。

    将词汇表作为天然的共享坐标系：
      1. hidden @ W_src.T → logits [vocab_size]
      2. softmax(logits/T) → 概率分布
      3. probs @ W_tgt → 目标嵌入 [D_tgt]

    要求两个模型共享相同的 tokenizer（相同的 vocab_size）。
    零学习参数 — 无需 calibration。

    参数:
        hidden_state: 形状为 [..., D_src] 的类数组对象。
        source_lm_head_weight: 源模型的输出头 [vocab_size, D_src]。
        target_embed_weight: 目标模型的输入嵌入 [vocab_size, D_tgt]。
        temperature: Softmax 温度。越低越尖锐（接近 argmax）。
        target_norm: 可选标量 — 目标模型输入嵌入的平均 L2 范数。
            若提供，输出将 L2 归一化到该值。
        return_metrics: 若为 True，返回 (projected, metrics_dict)。

    返回:
        形状为 [..., D_tgt] 的 projection 结果 numpy 数组。若 return_metrics=True，
        返回 (projected, {"entropy": ..., "max_prob": ...})。
    """
    if temperature <= 0:
        raise ValueError(
            f"temperature must be positive, got {temperature}. "
            "Use a small value like 0.01 for near-argmax behavior."
        )

    h = _to_numpy(hidden_state)
    w_src = _to_numpy(source_lm_head_weight)
    w_tgt = _to_numpy(target_embed_weight)

    # 对齐词汇维度 — 同族模型可能以不同方式填充嵌入表
    # （例如为了张量并行）。截断到包含所有真实 token 嵌入的
    # 共享前缀部分。
    shared_vocab = min(w_src.shape[0], w_tgt.shape[0])
    if w_src.shape[0] != w_tgt.shape[0]:
        w_src = w_src[:shared_vocab]
        w_tgt = w_tgt[:shared_vocab]

    # hidden @ W_src^T → logits [..., vocab_size]
    logits = h @ w_src.T

    # softmax → 共享词汇表上的概率分布
    probs = _softmax(logits / temperature)

    metrics = None
    if return_metrics:
        log_probs = np.log(np.maximum(probs, 1e-12))
        entropy = -(probs * log_probs).sum(axis=-1)
        max_prob = probs.max(axis=-1)
        # Top-k 差距
        if probs.shape[-1] >= 2:
            top2_idx = np.argpartition(probs, -2, axis=-1)[..., -2:]
            top2_vals = np.take_along_axis(probs, top2_idx, axis=-1)
            top1 = top2_vals.max(axis=-1)
            top2 = top2_vals.min(axis=-1)
        else:
            top1 = max_prob
            top2 = np.zeros_like(top1)
        logit_gap = top1 - top2
        h_norm = np.linalg.norm(h, axis=-1)
        metrics = {
            "entropy": entropy,
            "max_prob": max_prob,
            "logit_gap": logit_gap,
            "hidden_state_norm": h_norm,
        }

    # probs @ W_tgt → 目标嵌入 [..., D_tgt]
    projected = probs @ w_tgt

    # 归一化到目标嵌入范数
    if target_norm is not None:
        tn = _to_scalar(target_norm)
        pnorm = np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-6)
        projected = projected * (tn / pnorm)

    if return_metrics:
        # 与最近目标 token 嵌入的余弦相似度
        proj_norm = np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-6)
        proj_normalized = projected / proj_norm
        tgt_norm_arr = np.maximum(np.linalg.norm(w_tgt, axis=-1, keepdims=True), 1e-6)
        tgt_normalized = w_tgt / tgt_norm_arr
        cos_sims = proj_normalized @ tgt_normalized.T  # [..., vocab_size]
        metrics["nearest_cos_sim"] = cos_sims.max(axis=-1)
        return projected, metrics

    return projected
