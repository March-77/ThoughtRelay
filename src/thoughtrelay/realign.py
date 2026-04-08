"""THOUGHTRELAY 重对齐矩阵计算与应用。

从 LatentMAS models.py:158-213 移植而来。
用于将隐藏状态从输出空间映射回输入嵌入空间，实现同一模型的潜在空间通信。

需要 torch —— 本模块使用懒加载（lazy import），因此核心 SDK 在没有 torch 时也能正常工作。
"""
import os
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

from .errors import RealignmentError
from ._torch_compat import require_torch as _require_torch


def _to_numpy(x: Any) -> np.ndarray:
    """将 torch.Tensor 或 numpy 数组转换为 numpy float32。"""
    if hasattr(x, "detach"):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _to_scalar(x: Any) -> float:
    """从 torch 标量张量中提取 float，或其他类型直接透传。"""
    if hasattr(x, "item"):
        return float(x.item())
    return float(x)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定的 softmax。"""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

# 重对齐矩阵的缓存目录
_CACHE_DIR = Path(os.environ.get("THOUGHTRELAY_CACHE_DIR", str(Path.home() / ".thoughtrelay"))) / "realign"


def needs_realignment(model_or_config: Any) -> bool:
    """检查模型是否需要重对齐（即权重未绑定）。

    绑定了输入/输出嵌入的模型（tie_word_embeddings=True）不需要
    重对齐，因为嵌入空间已经相同。

    参数:
        model_or_config: HuggingFace 模型、配置或字典。

    返回:
        如果需要重对齐则返回 True（权重未绑定）。
    """
    if isinstance(model_or_config, dict):
        config_dict = model_or_config
    elif hasattr(model_or_config, "config"):
        config_dict = model_or_config.config.to_dict()
    elif hasattr(model_or_config, "to_dict"):
        config_dict = model_or_config.to_dict()
    else:
        # 无法确定时默认需要重对齐
        return True

    # 如果 tie_word_embeddings 为 True，则不需要重对齐
    return not config_dict.get("tie_word_embeddings", False)


def compute_target_norm(model: Any, device: Optional[str] = None) -> Any:
    """计算来自输入嵌入的目标范数（target norm）。

    即使是权重绑定的模型（tied-weight models）也需要此操作：
    来自 transformer 最后一层的隐藏状态，其范数与输入嵌入向量存在差异，
    因此我们在通过 inputs_embeds 注入前，总是先归一化到 target_norm。

    参数:
        model: HuggingFace PreTrainedModel 模型。
        device: 目标设备，默认为模型所在的设备。

    返回:
        标量张量：输入嵌入向量的平均 L2 范数。
    """
    torch = _require_torch()

    input_embeds = (
        model.get_input_embeddings()
        if hasattr(model, "get_input_embeddings")
        else None
    )
    if input_embeds is None or not hasattr(input_embeds, "weight"):
        raise RealignmentError(
            "Cannot compute target norm: input embedding weights not accessible."
        )

    if device is None:
        device = str(next(model.parameters()).device)

    input_weight = input_embeds.weight.detach().to(device=device, dtype=torch.float32)
    return input_weight.norm(dim=1).mean().detach()


def compute_realignment_matrix(
    model: Any,
    lambda_reg: float = 1e-5,
    device: Optional[str] = None,
) -> Tuple[Any, Any]:
    """计算重对齐矩阵 W_realign 和目标范数。

    求解公式：W_realign = (E_out^T E_out + λI)^{-1} E_out^T E_in

    其中 E_in = 输入嵌入矩阵，E_out = 输出嵌入矩阵（即 lm_head）。

    参数:
        model: HuggingFace PreTrainedModel。
        lambda_reg: Gram 矩阵的正则化系数。
        device: 目标设备，默认为模型所在的设备。

    返回:
        元组 (W_realign 张量, target_norm 标量张量)。
    """
    torch = _require_torch()

    input_embeds = (
        model.get_input_embeddings()
        if hasattr(model, "get_input_embeddings")
        else None
    )
    output_embeds = (
        model.get_output_embeddings()
        if hasattr(model, "get_output_embeddings")
        else None
    )
    if output_embeds is None:
        output_embeds = getattr(model, "lm_head", None)

    if (
        input_embeds is None
        or output_embeds is None
        or not hasattr(input_embeds, "weight")
        or not hasattr(output_embeds, "weight")
    ):
        raise RealignmentError(
            "Cannot compute realignment matrix: embedding weights not accessible."
        )

    if device is None:
        device = str(next(model.parameters()).device)

    input_weight = input_embeds.weight.detach().to(device=device, dtype=torch.float32)
    output_weight = output_embeds.weight.detach().to(device=device, dtype=torch.float32)

    if input_weight.shape[0] != output_weight.shape[0]:
        raise RealignmentError(
            f"Vocab size mismatch: input embeddings have {input_weight.shape[0]} rows, "
            f"output embeddings have {output_weight.shape[0]} rows. "
            f"Call model.resize_token_embeddings() to align them."
        )

    # Gram 矩阵：E_out^T E_out + λI
    gram = torch.matmul(output_weight.T, output_weight)
    reg = lambda_reg * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    gram = gram + reg

    # 右侧：E_out^T E_in
    rhs = torch.matmul(output_weight.T, input_weight)

    # 求解：W_realign = gram^{-1} @ rhs
    realign_matrix = torch.linalg.solve(gram, rhs)

    # 目标范数：输入嵌入的平均范数
    target_norm = input_weight.norm(dim=1).mean().detach()

    return realign_matrix, target_norm


def normalize_to_target(hidden_state: Any, target_norm: Any) -> np.ndarray:
    """将隐藏状态归一化到目标范数。

    所有模型（绑定和未绑定权重的）都需要此操作。来自
    最后一个 transformer 层的隐藏状态的范数与输入嵌入不同。
    遵循 LatentMAS，我们在通过 inputs_embeds 注入前总是先归一化。

    参数:
        hidden_state: 形状为 [..., hidden_dim] 的类数组对象。
        target_norm: 目标范数标量。

    返回:
        形状相同的归一化 numpy 数组。
    """
    h = _to_numpy(hidden_state)
    tn = _to_scalar(target_norm)

    current_norm = np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-6)
    return h * (tn / current_norm)


def project_to_embedding_space(
    hidden_state: Any,
    embed_weight: Any,
    temperature: float = 1.0,
) -> np.ndarray:
    """通过 softmax 软嵌入将隐藏状态投影到嵌入空间。

    对于权重绑定的模型（tied-weight models），单纯的归一化是无效的，
    因为来自 transformer 最后一层的隐藏状态与嵌入向量在方向结构上差异极大
    （与最近嵌入向量的余弦相似度通常只有 ~0.24）。

    因此我们采用以下方法：
    1. 计算 logits：hidden @ W^T
    2. 应用 softmax 得到词汇表上的概率分布
    3. 计算嵌入向量的加权平均：probs @ W

    这样可以产生一个有效的嵌入向量（与最近嵌入向量的余弦相似度接近 ~1.0），
    当通过 inputs_embeds 注入模型时，模型能够很好地理解它。

    参数:
        hidden_state: 类数组对象，形状为 [..., hidden_dim]。
        embed_weight: 嵌入权重矩阵，形状 [vocab_size, hidden_dim]。
        temperature: softmax 温度。温度越低越尖锐（越接近 argmax）。

    返回:
        与 hidden_state 形状相同的软嵌入 numpy 数组。
    """
    h = _to_numpy(hidden_state)
    w = _to_numpy(embed_weight)

    logits = h @ w.T
    probs = _softmax(logits / temperature)
    return probs @ w


def apply_realignment(
    hidden_state: Any,
    w_realign: Any,
    target_norm: Any,
) -> np.ndarray:
    """对隐藏状态应用重对齐。

    将隐藏状态从输出空间投影到输入嵌入空间，
    然后归一化以匹配输入嵌入范数。

    参数:
        hidden_state: 形状为 [..., hidden_dim] 的类数组对象。
        w_realign: 形状为 [hidden_dim, hidden_dim] 的重对齐矩阵。
        target_norm: 目标范数标量。

    返回:
        形状相同的已重对齐 numpy 数组。
    """
    h = _to_numpy(hidden_state)
    w = _to_numpy(w_realign)
    tn = _to_scalar(target_norm)

    aligned = h @ w

    aligned_norm = np.maximum(np.linalg.norm(aligned, axis=-1, keepdims=True), 1e-6)
    return aligned * (tn / aligned_norm)


def save_realignment_matrix(
    w_realign: Any,
    target_norm: Any,
    model_hash: str,
    cache_dir: Optional[Path] = None,
) -> Path:
    """将重对齐矩阵保存到磁盘缓存。

    参数:
        w_realign: 重对齐矩阵张量。
        target_norm: 目标范数标量张量。
        model_hash: 模型配置哈希值，用于文件名。
        cache_dir: 覆盖缓存目录。

    返回:
        保存文件的路径。
    """
    torch = _require_torch()

    save_dir = cache_dir or _CACHE_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    path = save_dir / f"{model_hash}.pt"
    torch.save({"w_realign": w_realign.cpu(), "target_norm": target_norm.cpu()}, path)
    return path


def load_realignment_matrix(
    model_hash: str,
    device: str = "cpu",
    cache_dir: Optional[Path] = None,
) -> Optional[Tuple[Any, Any]]:
    """从磁盘缓存加载重对齐矩阵。

    参数:
        model_hash: 模型配置哈希值。
        device: 加载张量的目标设备。
        cache_dir: 覆盖缓存目录。

    返回:
        元组 (W_realign, target_norm)，如果未缓存则返回 None。
    """
    torch = _require_torch()

    load_dir = cache_dir or _CACHE_DIR
    path = load_dir / f"{model_hash}.pt"

    if not path.exists():
        return None

    data = torch.load(path, map_location=device, weights_only=True)
    return data["w_realign"], data["target_norm"]


def get_or_compute_realignment(
    model: Any,
    model_hash: str,
    device: Optional[str] = None,
    cache_dir: Optional[Path] = None,
) -> Tuple[Any, Any]:
    """从缓存加载重对齐矩阵，如果不存在则计算并保存。

    参数:
        model: HuggingFace PreTrainedModel。
        model_hash: 模型配置哈希值，用于缓存查找。
        device: 目标设备。
        cache_dir: 覆盖缓存目录。

    返回:
        元组 (W_realign, target_norm)。
    """
    target_device = device or str(next(model.parameters()).device)

    # 尝试从缓存加载
    cached = load_realignment_matrix(model_hash, device=target_device, cache_dir=cache_dir)
    if cached is not None:
        return cached

    # 计算并保存
    w_realign, target_norm = compute_realignment_matrix(model, device=target_device)
    save_realignment_matrix(w_realign, target_norm, model_hash, cache_dir=cache_dir)

    return w_realign, target_norm
