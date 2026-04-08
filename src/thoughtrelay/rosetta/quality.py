"""跨模型 rosetta projection 的单次传输质量门控。

评估给定的传输是否可能通过 latent projection 产生有用的结果，
或者是否建议使用 JSON 回退。

主要信号：源提示 token 数量。单嵌入 rosetta 对短结构化提示
（<300 token）有效，但对更长的提示会显著退化。
已在 4 个基准 × 3 个 rosetta 配置上验证：
  - GSM8K 跨族：65% (<300 token) → 41% (300-500 token)
  - HumanEval 同族：61% (<300) → 40% (300-500) → 19% (500+)
  - 即使是反向 rosetta（强配置）：87% → 84% → 55% (500+)
提示长度是信息密度的零成本代理指标。

次要信号（可选）：隐状态的有效秩比率。高有效秩意味着信息
分布在许多维度上，单个嵌入无法捕捉。默认关闭；
为未来验证预留。

用法::

    from thoughtrelay.rosetta.quality import assess_transfer

    result = assess_transfer(prompt_tokens=len(input_ids[0]))
    if result.recommend_latent:
        # 继续使用 rosetta projection
        ...
    else:
        # 回退到 JSON 文本传输
        ...
"""

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class TransferQualityConfig:
    """单次传输质量门控的配置。

    属性:
        max_prompt_tokens: 推荐使用 latent 传输的最大提示 token 数。
            默认 300，已在 GSM8K、HumanEval 和 HotpotQA rosetta
            基准上验证。超过 300 token 时，准确率在所有配置中
            下降 20-30pp。
        check_effective_rank: 是否计算隐状态的有效秩比率作为
            次要信号。需要 torch 和 hidden_states 张量。
            默认关闭。
        max_effective_rank_ratio: 有效秩比率的阈值。
            超过此值建议使用 JSON 回退。
            仅在 check_effective_rank=True 时使用。
    """

    max_prompt_tokens: int = 300
    check_effective_rank: bool = False
    max_effective_rank_ratio: float = 0.8


@dataclass
class TransferQualityResult:
    """单次传输质量评估的结果。

    属性:
        recommend_latent: 若推荐 latent 传输则为 True，
            若推荐 JSON 回退则为 False。
        prompt_tokens: 被评估的提示 token 数量。
        reason: 人类可读的推荐解释。
        effective_rank_ratio: 隐状态的有效秩比率，
            若未计算则为 None。
    """

    recommend_latent: bool
    prompt_tokens: int
    reason: str
    effective_rank_ratio: Optional[float] = None


def _compute_effective_rank_ratio(hidden_states: Any) -> float:
    """通过 SVD 计算隐状态的有效秩比率。

    有效秩 (Roy & Vetterli, 2007) 衡量信息在奇异值上分布的
    程度。比率接近 1.0 表示信息均匀分布（难以压缩到 1 个嵌入中）；
    接近 0.0 表示集中在少数维度上。

    参数:
        hidden_states: 形状为 [seq_len, D] 或 [1, seq_len, D] 的类数组对象。

    返回:
        [0, 1] 范围内的比率，越高表示分布越分散。
    """
    import numpy as np

    if hasattr(hidden_states, "detach"):
        t = hidden_states.detach().cpu().float().numpy()
    else:
        t = np.asarray(hidden_states, dtype=np.float32)

    # 去除批次维度（如果存在）：[1, seq, D] → [seq, D]
    if t.ndim == 3:
        t = t.squeeze(0)

    if t.ndim != 2 or t.shape[0] < 2:
        return 0.0

    # 在 [seq_len, D] 上进行 SVD
    s = np.linalg.svd(t, compute_uv=False)

    # 避免除以零
    s_sum = s.sum()
    if s_sum == 0:
        return 0.0

    # 归一化奇异值 → 概率分布
    p = s / s_sum

    # 分布的 Shannon 熵
    log_p = np.log(p + 1e-12)
    entropy = float(-(p * log_p).sum())

    # 最大熵 = log(min(seq_len, D))
    max_entropy = float(np.log(min(t.shape[0], t.shape[1])))

    if max_entropy == 0:
        return 0.0

    return entropy / max_entropy


def assess_transfer(
    prompt_tokens: int,
    hidden_states: Any = None,
    config: Optional[TransferQualityConfig] = None,
) -> TransferQualityResult:
    """评估跨模型传输应使用 latent 还是 JSON。

    此函数仅为建议 — 调用者自行决定如何处理结果。

    参数:
        prompt_tokens: 源提示中的 token 数量。
        hidden_states: 可选的隐状态张量，形状为
            [seq_len, D] 或 [1, seq_len, D]。仅在
            config.check_effective_rank=True 时使用。
        config: 质量门控配置。若为 None 则使用默认值。

    返回:
        包含推荐和理由的 TransferQualityResult。
    """
    if config is None:
        config = TransferQualityConfig()

    effective_rank_ratio: Optional[float] = None

    # 主要门控：提示 token 数量
    if prompt_tokens > config.max_prompt_tokens:
        return TransferQualityResult(
            recommend_latent=False,
            prompt_tokens=prompt_tokens,
            reason=(
                f"prompt_tokens={prompt_tokens} exceeds "
                f"max_prompt_tokens={config.max_prompt_tokens}; "
                f"single embedding unlikely to capture sufficient information"
            ),
            effective_rank_ratio=None,
        )

    # 次要门控：有效秩（可选）
    if config.check_effective_rank and hidden_states is not None:
        effective_rank_ratio = _compute_effective_rank_ratio(hidden_states)
        if effective_rank_ratio > config.max_effective_rank_ratio:
            return TransferQualityResult(
                recommend_latent=False,
                prompt_tokens=prompt_tokens,
                reason=(
                    f"effective_rank_ratio={effective_rank_ratio:.3f} exceeds "
                    f"max={config.max_effective_rank_ratio}; "
                    f"information too spread for single-embedding transfer"
                ),
                effective_rank_ratio=effective_rank_ratio,
            )

    return TransferQualityResult(
        recommend_latent=True,
        prompt_tokens=prompt_tokens,
        reason="transfer within quality thresholds",
        effective_rank_ratio=effective_rank_ratio,
    )
