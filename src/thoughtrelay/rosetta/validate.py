"""在会话开始时验证跨模型 projection 质量。

两级验证：
1. 余弦相似度（快速门控，~1ms）：projection 源隐状态，
   与目标嵌入比较。若 cos_sim < 阈值，跳过困惑度并返回 JSON。
2. 伪困惑度（~30ms）：将 projection 后的嵌入作为 inputs_embeds
   输入目标模型，计算与已知下一个 token 的交叉熵。
   仅在两个模型共享相同 tokenizer 时可用。

返回推荐的 CommunicationMode（LATENT / JSON）。
"""

from dataclasses import dataclass
from typing import Any, List, Optional

from .._torch_compat import require_torch as _require_torch
from ..types import CommunicationMode, ProjectionMethod
from .calibrate import THOUGHTRELAYMap, _have_shared_vocab

# 五个测试句子 — 分别来自 DEFAULT_ANCHORS 中的五个类别
VALIDATION_TEXTS: List[str] = [
    "The quick brown fox jumps over the lazy dog.",
    "Explain the difference between a stack and a queue in computer science.",
    "If x plus three equals seven, then x equals four.",
    "def hello_world(): print('Hello, world!')",
    "Bonjour, comment allez-vous aujourd'hui?",
]


@dataclass
class ValidationConfig:
    """projection 质量验证的阈值。"""

    cosine_sim_threshold: float = 0.5  # 低于此值 → 立即使用 JSON（跳过困惑度）
    perplexity_json: float = 100.0     # 高于此值 → JSON，等于或低于 → LATENT
    num_test_texts: int = 5


@dataclass
class ValidationResult:
    """projection 质量验证的结果。"""

    cosine_similarity: float                   # 测试向量上的平均余弦相似度
    perplexity: Optional[float]                # 若共享 tokenizer 不可用则为 None
    recommended_mode: CommunicationMode
    detail: str                                # 人类可读的解释


def _extract_per_token_hidden_states(
    model: Any,
    tokenizer: Any,
    texts: List[str],
    device: str,
) -> Any:
    """将文本输入模型并收集每个 token 的最后一层隐状态。

    返回张量列表，每个形状为 [seq_len, hidden_dim]。
    """
    torch = _require_torch()

    all_hidden = []
    for text in texts:
        encoded = tokenizer(
            text, return_tensors="pt", add_special_tokens=True,
            truncation=True, max_length=128,
        )
        input_ids = encoded["input_ids"].to(device)
        if "attention_mask" in encoded:
            attention_mask = encoded["attention_mask"].to(device)
        else:
            attention_mask = torch.ones_like(input_ids)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )

        # 最后一层隐状态，所有 token：[seq_len, hidden_dim]
        hidden = outputs.hidden_states[-1][0].to(torch.float32)
        all_hidden.append((hidden, input_ids[0]))

    return all_hidden


def _compute_cosine_similarity(
    projected: Any,
    target_embeds: Any,
    token_ids: Any,
    is_next_token: bool = False,
) -> float:
    """计算 projection 向量与目标嵌入之间的平均余弦相似度。

    参数:
        projected: projection 后的隐状态 [seq_len, D_tgt]。
        target_embeds: 目标输入嵌入权重矩阵 [vocab_size, D_tgt]。
        token_ids: token ID [seq_len]。
        is_next_token: 若为 True，projected[i] 预测 token_ids[i+1]（vocab-mediated）。
            若为 False，projected[i] 对应 token_ids[i]（学习到的映射）。

    返回:
        所有比较位置上的平均余弦相似度。
    """
    torch = _require_torch()

    if is_next_token:
        # Vocab-mediated：hidden[i] → lm_head → softmax → 下一个 token 嵌入。
        # 比较 projected[i] 与 target_embed[token_ids[i+1]]。
        if projected.shape[0] < 2:
            return 0.0
        proj = projected[:-1]           # [seq_len-1, D_tgt]
        target_vecs = target_embeds[token_ids[1:]].to(
            dtype=torch.float32, device=proj.device
        )
    else:
        # 学习到的映射：projected[i] 映射到同位置嵌入。
        proj = projected
        target_vecs = target_embeds[token_ids].to(
            dtype=torch.float32, device=proj.device
        )

    # 归一化并计算余弦相似度
    proj_norm = proj / proj.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    tgt_norm = target_vecs / target_vecs.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    cos_sims = (proj_norm * tgt_norm).sum(dim=-1)
    return cos_sims.mean().item()


def _compute_pseudo_perplexity(
    model: Any,
    projected_last_hidden: Any,
    token_ids: Any,
    device: str,
) -> float:
    """衡量目标模型在接收到 projection 后的嵌入后是否能正常工作。

    模拟管道使用 projection 的方式：注入一个 projection 后的嵌入
    （源模型最后一个 token 的隐状态）来引导目标模型的上下文，
    然后输入实际文本 token 并测量预测质量。

    困惑度 = exp(文本部分上的平均交叉熵)。

    参数:
        model: 目标模型。
        projected_last_hidden: projection 后的最后一个 token 隐状态 [D_tgt]。
        token_ids: 来自共享 tokenizer 的 token ID [seq_len]。
        device: 计算设备。

    返回:
        伪困惑度分数。
    """
    torch = _require_torch()

    if token_ids.shape[0] < 2:
        return float("inf")

    model_dtype = next(model.parameters()).dtype

    # 获取目标模型自身的文本 token 嵌入
    tgt_input_embeds = model.get_input_embeddings()
    text_embeds = tgt_input_embeds(token_ids.to(device))  # [seq_len, D_tgt]

    # 在前面添加单个 projection 后的嵌入作为上下文 token：
    # [projected_embed, text_embed[0], text_embed[1], ..., text_embed[N-1]]
    proj_embed = projected_last_hidden.unsqueeze(0).to(
        device=device, dtype=model_dtype,
    )  # [1, D_tgt]
    combined = torch.cat([proj_embed, text_embeds], dim=0)  # [1+seq_len, D_tgt]
    combined = combined.unsqueeze(0).to(model_dtype)  # [1, 1+seq_len, D_tgt]

    with torch.no_grad():
        outputs = model(
            inputs_embeds=combined,
            return_dict=True,
        )

    # logits: [1, 1+seq_len, vocab_size]
    logits = outputs.logits[0].to(torch.float32)  # [1+seq_len, vocab_size]

    # 仅对文本部分评分：logits[i] 预测位置 i 之后的 token。
    # 位置 0 = projection 嵌入 → logits[0] 预测 token_ids[0]
    # 位置 1 = text_embed[0]   → logits[1] 预测 token_ids[1]
    # ...
    # 位置 N = text_embed[N-1] → logits[N] 预测 token_ids[N]（不存在）
    # 因此：用 logits[0..N-1] 对比 token_ids[0..N-1] 进行评分
    score_logits = logits[:token_ids.shape[0]]        # [seq_len, vocab_size]
    score_labels = token_ids.to(device)               # [seq_len]

    loss = torch.nn.functional.cross_entropy(score_logits, score_labels)
    perplexity = torch.exp(loss).item()

    return perplexity


def _apply_projection(
    hidden_states: Any,
    thoughtrelay_map: THOUGHTRELAYMap,
    source_model: Any,
) -> Any:
    """将 THOUGHTRELAY 映射 projection 应用到隐状态。

    使用与运行时相同的代码路径：vocab-mediated 映射使用
    vocabulary_mediated_projection，学习到的映射使用
    apply_cross_model_projection。

    返回 torch 张量（将 projection 函数的 numpy 结果转换）。
    """
    torch = _require_torch()

    if thoughtrelay_map.method == ProjectionMethod.VOCAB_MEDIATED:
        from .project import vocabulary_mediated_projection
        source_lm_head = source_model.get_output_embeddings()
        if source_lm_head is None:
            source_lm_head = getattr(source_model, "lm_head", None)
        result = vocabulary_mediated_projection(
            hidden_states,
            source_lm_head_weight=source_lm_head.weight,
            target_embed_weight=thoughtrelay_map.w_map,
            target_norm=thoughtrelay_map.target_norm,
        )
    elif thoughtrelay_map.method == ProjectionMethod.VOCAB_OVERLAP:
        from .project import vocab_overlap_projection
        source_lm_head = source_model.get_output_embeddings()
        if source_lm_head is None:
            source_lm_head = getattr(source_model, "lm_head", None)
        result = vocab_overlap_projection(
            hidden_states,
            source_lm_head_weight=source_lm_head.weight,
            shared_target_embed_weight=thoughtrelay_map.w_map,
            src_indices=thoughtrelay_map.src_indices,
            target_norm=thoughtrelay_map.target_norm,
        )
    else:
        from .project import apply_cross_model_projection
        result = apply_cross_model_projection(
            hidden_states, thoughtrelay_map.w_map, thoughtrelay_map.target_norm, thoughtrelay_map.bias
        )

    # Projection 函数返回 numpy — 转换为 torch 用于验证
    if not isinstance(result, torch.Tensor):
        device = str(next(source_model.parameters()).device)
        result = torch.from_numpy(result).to(device=device, dtype=torch.float32)
    return result


def validate_projection(
    source_model: Any,
    target_model: Any,
    thoughtrelay_map: THOUGHTRELAYMap,
    source_tokenizer: Any,
    target_tokenizer: Any,
    config: Optional[ValidationConfig] = None,
    device: Optional[str] = None,
) -> ValidationResult:
    """验证跨模型 projection 质量。

    将测试句子输入源模型，通过 THOUGHTRELAY 映射 projection 隐状态，
    并测量与目标模型的质量指标。

    参数:
        source_model: 源 HuggingFace 模型。
        target_model: 目标 HuggingFace 模型。
        thoughtrelay_map: THOUGHTRELAYMap（vocab_mediated 或 vocab_overlap）。
        source_tokenizer: 源模型的 tokenizer。
        target_tokenizer: 目标模型的 tokenizer。
        config: 验证阈值。默认为 ValidationConfig()。
        device: 计算设备。默认使用源模型的设备。

    返回:
        包含 cosine_similarity、perplexity、recommended_mode
        和人类可读 detail 字符串的 ValidationResult。
    """
    torch = _require_torch()

    if config is None:
        config = ValidationConfig()
    if device is None:
        device = str(next(source_model.parameters()).device)

    texts = VALIDATION_TEXTS[: config.num_test_texts]

    # 获取目标输入嵌入权重用于余弦相似度比较
    tgt_input_embeds = target_model.get_input_embeddings()
    tgt_embed_weight = tgt_input_embeds.weight.detach().to(torch.float32)

    # 从源模型提取每个 token 的隐状态
    source_data = _extract_per_token_hidden_states(
        source_model, source_tokenizer, texts, device,
    )

    # Vocab-mediated projection 通过 lm_head → softmax，预测
    # 下一个 token。余弦相似度必须比较 projected[i] 与
    # token_ids[i+1] 的嵌入，而非 token_ids[i]。
    is_next_token = thoughtrelay_map.method in (ProjectionMethod.VOCAB_MEDIATED, ProjectionMethod.VOCAB_OVERLAP)

    # Projection 并计算余弦相似度
    all_cos_sims = []
    projected_list = []
    token_ids_list = []

    for hidden_states, token_ids in source_data:
        projected = _apply_projection(hidden_states, thoughtrelay_map, source_model)
        projected_list.append(projected)
        token_ids_list.append(token_ids)

        cos_sim = _compute_cosine_similarity(
            projected, tgt_embed_weight, token_ids, is_next_token=is_next_token,
        )
        all_cos_sims.append(cos_sim)

    mean_cos_sim = sum(all_cos_sims) / len(all_cos_sims)

    # 快速门控：低余弦相似度 → 立即使用 JSON
    if mean_cos_sim < config.cosine_sim_threshold:
        return ValidationResult(
            cosine_similarity=mean_cos_sim,
            perplexity=None,
            recommended_mode=CommunicationMode.JSON,
            detail=(
                f"cos_sim={mean_cos_sim:.3f} < {config.cosine_sim_threshold} "
                f"threshold — projection unreliable, using JSON"
            ),
        )

    # 伪困惑度（仅在共享 tokenizer 时可用）
    shared_vocab = _have_shared_vocab(source_tokenizer, target_tokenizer)
    if not shared_vocab:
        # 没有共享 tokenizer 无法计算困惑度 — 仅使用余弦相似度
        if mean_cos_sim > 0.8:
            mode = CommunicationMode.LATENT
            detail = (
                f"cos_sim={mean_cos_sim:.3f} (high) — no shared tokenizer "
                f"for perplexity check, recommending LATENT"
            )
        else:
            mode = CommunicationMode.LATENT
            detail = (
                f"cos_sim={mean_cos_sim:.3f} (moderate) — no shared tokenizer "
                f"for perplexity check, recommending LATENT"
            )
        return ValidationResult(
            cosine_similarity=mean_cos_sim,
            perplexity=None,
            recommended_mode=mode,
            detail=detail,
        )

    # 计算所有测试句子的伪困惑度。
    # 使用最后一个 token 的 projection 隐状态（与管道注入
    # 单个嵌入来引导目标模型 KV-cache 的方式一致）。
    all_ppl = []
    for projected, token_ids in zip(projected_list, token_ids_list):
        last_projected = projected[-1]  # [D_tgt] — 最后一个 token 的 projection
        ppl = _compute_pseudo_perplexity(
            target_model, last_projected, token_ids, device,
        )
        all_ppl.append(ppl)

    mean_ppl = sum(all_ppl) / len(all_ppl)

    # 阈值决策
    if mean_ppl > config.perplexity_json:
        mode = CommunicationMode.JSON
        detail = (
            f"cos_sim={mean_cos_sim:.3f}, perplexity={mean_ppl:.1f} "
            f"> {config.perplexity_json} — projection unreliable, using JSON"
        )
    else:
        mode = CommunicationMode.LATENT
        detail = (
            f"cos_sim={mean_cos_sim:.3f}, perplexity={mean_ppl:.1f} "
            f"— projection viable, using LATENT"
        )

    return ValidationResult(
        cosine_similarity=mean_cos_sim,
        perplexity=mean_ppl,
        recommended_mode=mode,
        detail=detail,
    )
