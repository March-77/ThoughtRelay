"""基准测试的文本生成、prompt 渲染和分词工具。"""

import inspect
from typing import Any, Dict, List, Optional, Tuple

import torch


def render_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    """使用 tokenizer's chat template 将聊天消息渲染为字符串。"""
    tpl = getattr(tokenizer, "chat_template", None)
    if tpl:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    # 没有 chat template 的模型的回退方案
    segments = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        segments.append(f"<|{role}|>\n{content}\n</|{role}|>")
    segments.append("<|assistant|>")
    return "\n".join(segments)


def tokenize_prompt(
    tokenizer: Any, prompt_text: str, device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """将渲染后的 prompt 字符串分词，返回 (input_ids, attention_mask)。"""
    encoded = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    return input_ids, attention_mask


@torch.no_grad()
def generate_text(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    device: str,
    past_key_values: Optional[Any] = None,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> Tuple[str, Optional[Any]]:
    """从 input_ids 生成文本，可选择使用预填充的 KV-cache。

    返回 (generated_text, past_key_values)。
    """
    prompt_len = attention_mask.sum(dim=1).tolist()[0]

    cache_position = None
    if past_key_values is not None:
        # 获取过去的序列长度
        try:
            from transformers.cache_utils import Cache
            if isinstance(past_key_values, Cache):
                past_len = past_key_values.get_seq_length()
            else:
                past_len = past_key_values[0][0].shape[-2]
        except ImportError:
            past_len = past_key_values[0][0].shape[-2]

        cache_position = torch.arange(
            past_len,
            past_len + input_ids.shape[-1],
            dtype=torch.long,
            device=device,
        )
        # 扩展 attention mask 以覆盖过去的 token
        if past_len > 0:
            past_mask = torch.ones(
                (attention_mask.shape[0], past_len),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat([past_mask, attention_mask], dim=-1)

    generate_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "do_sample": True,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": True,
        "past_key_values": past_key_values,
    }

    if cache_position is not None:
        prepare_params = set(
            inspect.signature(model.prepare_inputs_for_generation).parameters
        )
        forward_params = set(inspect.signature(model.forward).parameters)
        if "cache_position" in prepare_params or "cache_position" in forward_params:
            generate_kwargs["cache_position"] = cache_position

    outputs = model.generate(**generate_kwargs)

    generated_ids = outputs.sequences[0, prompt_len:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return text, getattr(outputs, "past_key_values", None)
