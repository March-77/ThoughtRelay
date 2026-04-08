"""THOUGHTRELAY 的 HuggingFace Transformers 连接器。

封装 HuggingFace PreTrainedModel + tokenizer，提供 EngineConnector
接口用于隐式通信。

需要 torch 和 transformers — 使用延迟导入。
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

from ..context import THOUGHTRELAYContext
from ..errors import EngineNotAvailableError, IncompatibleModelsError, RealignmentError
from ..handshake import compute_model_hash, extract_model_identity
from ..realign import (
    apply_realignment,
    compute_target_norm,
    get_or_compute_realignment,
    needs_realignment,
    project_to_embedding_space,
)
from ..types import ModelIdentity
from .base import EngineConnector, _render_prompt, _tokenize_prompt

logger = logging.getLogger(__name__)


def _require_deps():
    """检查 torch 和 transformers 是否可用。"""
    try:
        import torch
    except ImportError:
        raise EngineNotAvailableError(
            "huggingface (requires torch). Install with: pip install thoughtrelay[hf]"
        )
    try:
        import transformers
    except ImportError:
        raise EngineNotAvailableError(
            "huggingface (requires transformers). Install with: pip install thoughtrelay[hf]"
        )
    return torch, transformers


def _past_length(past_kv: Any) -> int:
    """从 past_key_values 获取序列长度。"""
    if past_kv is None:
        return 0
    try:
        from transformers.cache_utils import Cache
        if isinstance(past_kv, Cache):
            return past_kv.get_seq_length()
    except ImportError:
        pass
    if isinstance(past_kv, (tuple, list)) and len(past_kv) > 0:
        first = past_kv[0]
        if isinstance(first, (tuple, list)) and len(first) > 0:
            return first[0].shape[-2]
    return 0


def _to_messages(prompt: Union[str, List[Dict[str, str]]]) -> List[Dict[str, str]]:
    """将 prompt 标准化为聊天消息字典列表。"""
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return prompt


class HuggingFaceConnector(EngineConnector):
    """HuggingFace Transformers 模型的引擎连接器。

    接受预加载的 model+tokenizer 或从 model_id 加载。

    示例:
        >>> from transformers import AutoModelForCausalLM, AutoTokenizer
        >>> model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B")
        >>> connector = HuggingFaceConnector(model=model, tokenizer=tokenizer)
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        model_id: Optional[str] = None,
        device: Optional[str] = None,
    ):
        torch, transformers = _require_deps()

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        elif model_id is not None:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(model_id)
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
        else:
            raise ValueError("Provide either (model, tokenizer) or model_id")

        if device:
            self.device = device
            self.model = self.model.to(device)
        else:
            self.device = str(next(self.model.parameters()).device)

        # 确保 pad token（遵循 LatentMAS：先尝试 eos，然后添加 <pad>）
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            else:
                self.tokenizer.add_special_tokens({"pad_token": "<pad>"})
                self.model.resize_token_embeddings(len(self.tokenizer))

        self._model_hash = compute_model_hash(self.model.config.to_dict())
        self._identity = extract_model_identity(self.model, tokenizer=self.tokenizer)
        self._w_realign = None
        self._target_norm = None
        self._thoughtrelay_map_cache: Dict[str, Any] = {}  # source_hash → THOUGHTRELAYMap

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        device: Optional[str] = None,
        dtype: Optional[Any] = None,
        **model_kwargs: Any,
    ) -> "HuggingFaceConnector":
        """从 HuggingFace Hub 加载模型，自动检测设备和数据类型。

        参数:
            model_id: HuggingFace 模型标识符（例如 'Qwen/Qwen2.5-7B-Instruct'）。
            device: 目标设备。自动检测：cuda > mps > cpu。
            dtype: Torch 数据类型。自动检测：bfloat16 (cuda+bf16) > float16 (cuda) > float32。
            **model_kwargs: 传递给 AutoModelForCausalLM.from_pretrained() 的额外参数。

        返回:
            配置好的 HuggingFaceConnector，模型处于 eval 模式。
        """
        torch, transformers = _require_deps()

        # 自动检测设备
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        # 自动检测数据类型
        if dtype is None:
            if device == "cuda" and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            elif device == "cuda":
                dtype = torch.float16
            else:
                dtype = torch.float32

        # 如果用户在 kwargs 中指定了 device_map，跳过显式的 .to(device)
        has_device_map = "device_map" in model_kwargs

        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, **model_kwargs
        )
        model.eval()
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)

        if has_device_map:
            # device_map 处理放置；从参数推断设备
            return cls(model=model, tokenizer=tokenizer)
        return cls(model=model, tokenizer=tokenizer, device=device)

    def get_model_identity(self) -> ModelIdentity:
        return self._identity

    def extract_hidden_state(
        self,
        input_ids: Any,
        attention_mask: Optional[Any] = None,
        past_key_values: Optional[Any] = None,
    ) -> Tuple[Any, Any, Any]:
        """运行前向传播并提取隐藏状态 + KV-cache。

        返回:
            (last_hidden_state [B, D], all_hidden_states, past_key_values) 元组。
        """
        import torch

        if input_ids.dim() != 2:
            raise ValueError("input_ids must be 2D [batch, seq_len]")

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=self.device)
        else:
            attention_mask = attention_mask.to(self.device)

        # 如果使用 KV-cache，在前面拼接过去的注意力
        if past_key_values is not None:
            past_len = _past_length(past_key_values)
            if past_len > 0:
                past_mask = torch.ones(
                    (attention_mask.shape[0], past_len),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids.to(self.device),
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )

        last_hidden = outputs.hidden_states[-1][:, -1, :]  # [B, D]
        return last_hidden, outputs.hidden_states, outputs.past_key_values

    def inject_and_generate(
        self,
        inputs_embeds: Any,
        attention_mask: Optional[Any] = None,
        past_key_values: Optional[Any] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> Tuple[List[str], Any]:
        """从注入的嵌入生成文本。"""
        import torch

        if attention_mask is None:
            batch_size = inputs_embeds.shape[0]
            total_len = inputs_embeds.shape[1]
            if past_key_values is not None:
                total_len += _past_length(past_key_values)
            attention_mask = torch.ones(
                (batch_size, total_len), dtype=torch.long, device=self.device
            )

        with torch.no_grad():
            outputs = self.model.generate(
                inputs_embeds=inputs_embeds.to(self.device),
                attention_mask=attention_mask.to(self.device),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                past_key_values=past_key_values,
            )

        # 解码生成的 token（跳过 prompt token）。
        # model.generate() 的序列包含 [input_len + generated_len] —
        # 过去的 KV-cache 位置不包含在输出中。
        prompt_len = inputs_embeds.shape[1]
        texts = []
        for seq in outputs.sequences:
            generated_ids = seq[prompt_len:]
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            texts.append(text)

        return texts, getattr(outputs, "past_key_values", None)

    def get_embedding_weights(self) -> Tuple[Any, Any]:
        input_embeds = self.model.get_input_embeddings()
        output_embeds = self.model.get_output_embeddings()
        if output_embeds is None:
            output_embeds = getattr(self.model, "lm_head", None)
        return (
            input_embeds.weight if input_embeds else None,
            output_embeds.weight if output_embeds else None,
        )

    def tokenize(self, text: str) -> Any:
        return self.tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"].to(self.device)

    def needs_realignment(self) -> bool:
        return needs_realignment(self.model)

    def _ensure_realignment(self) -> Tuple[Any, Any]:
        """加载或计算对齐矩阵。"""
        if self._w_realign is None:
            self._w_realign, self._target_norm = get_or_compute_realignment(
                self.model, self._model_hash, device=self.device
            )
        return self._w_realign, self._target_norm

    def _ensure_target_norm(self) -> Any:
        """获取目标范数，必要时进行计算。

        目标范数对所有模型（绑定和未绑定权重）都是必需的，
        因为最后一个 transformer 层的隐藏状态具有与输入嵌入不同的范数。
        LatentMAS 始终进行归一化，即使没有投影。
        """
        if self._target_norm is None:
            self._target_norm = compute_target_norm(self.model, device=self.device)
        return self._target_norm

    def generate_latent_steps(
        self,
        input_ids: Any,
        latent_steps: int,
        attention_mask: Optional[Any] = None,
        past_key_values: Optional[Any] = None,
        collect_hidden_states: bool = False,
    ) -> Any:
        """运行 LatentMAS 隐式生成循环。

        执行 `latent_steps` 次前向传播，每次：
        1. 从最后一个 token 提取隐藏状态
        2. 应用对齐投影（未绑定权重模型）或仅归一化（绑定权重模型）
        3. 将对齐后的隐藏状态作为下一步的 inputs_embeds 输入
        4. 累积 KV-cache

        对 target_norm 的归一化**始终**应用，即使对于绑定权重的模型。
        这匹配 LatentMAS 的行为：最后一个 transformer 层的隐藏状态
        具有与输入嵌入不同的范数，注入未归一化的向量会给模型带来
        分布外的输入。

        移植自 LatentMAS models.py:276-350。

        参数:
            input_ids: Token ID [batch, seq_len]。
            latent_steps: 隐式思考步数。
            attention_mask: 可选的注意力掩码。
            past_key_values: 可选的先前 KV-cache。
            collect_hidden_states: 如果为 True，在每一步收集原始隐藏状态
                （对齐之前）并与 KV-cache 一起返回。

        返回:
            如果 collect_hidden_states 为 False：更新后的 past_key_values。
            如果 collect_hidden_states 为 True：(past_key_values,
                形状为 [1 + latent_steps, D] 的隐藏状态张量) 元组。
        """
        import torch

        if input_ids.dim() != 2:
            raise ValueError("input_ids must be 2D [batch, seq_len]")

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=self.device)
        else:
            attention_mask = attention_mask.to(self.device)

        # 在前面拼接过去的注意力
        if past_key_values is not None:
            past_len = _past_length(past_key_values)
            if past_len > 0:
                past_mask = torch.ones(
                    (attention_mask.shape[0], past_len),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)

        # 初始前向传播
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids.to(self.device),
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )

        past = outputs.past_key_values
        last_hidden = outputs.hidden_states[-1][:, -1, :]  # [B, D]

        collected_hidden = []
        if collect_hidden_states:
            collected_hidden.append(last_hidden.clone())

        # 确定对齐策略
        do_realign = self.needs_realignment()
        if do_realign:
            w_realign, target_norm = self._ensure_realignment()
            embed_weight = None
        else:
            # 绑定权重模型：将 hidden → logits → softmax → soft embedding 投影。
            # 简单归一化不起作用，因为隐藏状态方向
            # 与嵌入向量的余弦相似度非常低（约 0.24）。
            target_norm = None
            embed_weight = self.model.get_input_embeddings().weight

        # 隐式循环
        import numpy as np

        for step in range(latent_steps):
            if do_realign:
                latent_np = apply_realignment(last_hidden, w_realign, target_norm)
            else:
                # 绑定权重模型：通过词表投影获取有效的嵌入
                latent_np = project_to_embedding_space(
                    last_hidden, embed_weight, temperature=1.0
                )

            # 将 numpy 投影结果转换回 torch 用于模型前向传播
            latent_vec = torch.from_numpy(
                np.ascontiguousarray(latent_np)
            ).to(device=self.device, dtype=self.model.dtype)
            latent_embed = latent_vec.unsqueeze(1)  # [B, 1, D]

            # 为此步骤构建注意力掩码
            past_len = _past_length(past)
            latent_mask = torch.ones(
                (latent_embed.shape[0], past_len + 1),
                dtype=torch.long,
                device=self.device,
            )

            with torch.no_grad():
                outputs = self.model(
                    inputs_embeds=latent_embed,
                    attention_mask=latent_mask,
                    past_key_values=past,
                    use_cache=True,
                    output_hidden_states=True,
                    return_dict=True,
                )

            past = outputs.past_key_values
            last_hidden = outputs.hidden_states[-1][:, -1, :]

            if collect_hidden_states:
                collected_hidden.append(last_hidden.clone())

            # 遇到 NaN 时提前退出 — 继续执行只会累积无用的 KV 条目
            if torch.isnan(last_hidden).any():
                logger.warning(
                    "NaN in hidden state at latent step %d/%d — stopping early",
                    step + 1, latent_steps,
                )
                break

        if collect_hidden_states:
            # 每个元素是 [B, D]，实践中 B=1。
            # 沿 dim=0 拼接得到 [1 + latent_steps, D]（当 B=1 时）。
            return past, torch.cat(collected_hidden, dim=0)

        return past

    # --- 高层 API ---

    @property
    def can_think(self) -> bool:
        return True

    def think(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        steps: int = 20,
        context: Optional[THOUGHTRELAYContext] = None,
        _diagnostics: Optional[Any] = None,
    ) -> THOUGHTRELAYContext:
        """通过思考步骤生成隐式上下文。

        参数:
            prompt: 字符串（包装为用户消息）或聊天消息列表。
            steps: 隐式思考步数（必须 >= 1）。
            context: 可选的先前 think() 产生的 THOUGHTRELAYContext，用于继续。
            _diagnostics: 内部使用。预创建的 TransferDiagnostics 用于填充。

        返回:
            包含累积 KV-cache 的 THOUGHTRELAYContext。

        异常:
            ValueError: 如果 steps < 1。
            IncompatibleModelsError: 如果 context 来自不同的模型。
        """
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")

        messages = _to_messages(prompt)
        prompt_text = _render_prompt(self.tokenizer, messages)
        input_ids, attention_mask = _tokenize_prompt(
            self.tokenizer, prompt_text, self.device
        )

        past_kv = None
        accumulated_steps = 0
        if context is not None:
            if context.model_hash != self._model_hash:
                raise IncompatibleModelsError(
                    f"Context model_hash {context.model_hash!r} does not match "
                    f"this connector's model_hash {self._model_hash!r}. "
                    "Use the same model or serialize via to_bytes() for cross-model transfer."
                )
            past_kv = context.past_key_values
            accumulated_steps = context.num_steps

        past_kv, hidden_states = self.generate_latent_steps(
            input_ids, steps, attention_mask=attention_mask,
            past_key_values=past_kv, collect_hidden_states=True,
        )
        last_hidden = hidden_states[-1].unsqueeze(0)  # [1, D]

        # 始终开启：检查隐藏状态中的 NaN/Inf
        import warnings as _warnings
        import torch
        has_nan = bool(torch.isnan(hidden_states).any())
        has_inf = bool(torch.isinf(hidden_states).any())
        if has_nan:
            _warnings.warn(
                "THOUGHTRELAY: NaN detected in hidden states during think(). "
                "Downstream generation will likely produce garbage.",
                RuntimeWarning, stacklevel=2,
            )
        if has_inf:
            _warnings.warn(
                "THOUGHTRELAY: Inf detected in hidden states during think(). "
                "Downstream generation will likely produce garbage.",
                RuntimeWarning, stacklevel=2,
            )

        if _diagnostics is not None:
            _diagnostics.has_nan = has_nan
            _diagnostics.has_inf = has_inf
            _diagnostics.transfer_mode = "latent"
            _diagnostics.prompt_tokens = input_ids.shape[-1]

        # 范数轨迹（收集诊断信息时）
        if _diagnostics is not None:
            norms = [float(hidden_states[i].norm()) for i in range(hidden_states.shape[0])]
            _diagnostics.norm_trajectory = norms

        return THOUGHTRELAYContext(
            past_key_values=past_kv,
            model_hash=self._model_hash,
            num_steps=accumulated_steps + steps,
            seq_len=_past_length(past_kv),
            model_family=self._identity.model_family,
            hidden_dim=self._identity.hidden_dim,
            num_layers=self._identity.num_layers,
            last_hidden_state=last_hidden,
        )

    def generate(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        context: Optional[THOUGHTRELAYContext] = None,
        source: Optional["HuggingFaceConnector"] = None,
        cross_model: bool = False,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
        _diagnostics: Optional[Any] = None,
    ) -> str:
        """生成文本，可选地以 think() 产生的隐式上下文为条件。

        参数:
            prompt: 字符串（包装为用户消息）或聊天消息列表。
            context: 可选的 THOUGHTRELAYContext，用于条件生成。
            source: 可选的源 HuggingFaceConnector，用于跨模型投影。
                当提供且 context 来自不同模型时，自动处理校准、
                投影和 KV-cache 预填充。需要 ``cross_model=True``。
            cross_model: 必须为 True 以启用跨模型投影。
                跨模型 (Rosetta Stone) 是实验性的。默认 False。
            max_new_tokens: 最大生成 token 数。
            temperature: 采样温度。
            top_p: 核采样阈值。
            do_sample: 是否使用采样 (True) 或贪心解码 (False)。
            _diagnostics: 内部使用。预创建的 TransferDiagnostics 用于填充。

        返回:
            生成的文本字符串。

        异常:
            IncompatibleModelsError: 如果 context 来自不同的模型
                且未提供源连接器。
        """
        import torch

        # 跨模型：提供源连接器时自动投影
        if (
            source is not None
            and context is not None
            and context.model_hash != self._model_hash
        ):
            if not cross_model:
                import warnings as _warnings
                _warnings.warn(
                    "Cross-model projection (Rosetta Stone) is experimental. "
                    "Falling back to text-only generation (ignoring cross-model context). "
                    "Pass cross_model=True to connector.generate() to enable latent transfer.",
                    UserWarning,
                    stacklevel=2,
                )
                context = None
                source = None
            else:
                context = self._apply_rosetta_projection(
                    source, context, _diagnostics=_diagnostics,
                )

        messages = _to_messages(prompt)
        prompt_text = _render_prompt(self.tokenizer, messages)
        input_ids, attention_mask = _tokenize_prompt(
            self.tokenizer, prompt_text, self.device
        )

        past_kv = None

        # prompt_len 必须在用过去的 KV-cache 条目扩展 attention_mask 之前计算。
        # model.generate() 返回形状为 [input_ids_len + generated_len] 的序列 —
        # 过去的位置不包含在内。
        prompt_len = attention_mask.sum(dim=1).tolist()[0]

        if context is not None:
            if context.model_hash != self._model_hash:
                raise IncompatibleModelsError(
                    f"Context model_hash {context.model_hash!r} does not match "
                    f"this connector's model_hash {self._model_hash!r}. "
                    "Pass source= with the source connector for cross-model projection."
                )
            past_kv = context.past_key_values
            past_len = _past_length(past_kv)

            # cache_position 在 transformers >=5.0 中当提供 past_key_values 时
            # 由 generate() 内部管理。
            if past_len > 0:
                past_mask = torch.ones(
                    (attention_mask.shape[0], past_len),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)

        with torch.no_grad():
            gen_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
            )
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            if past_kv is not None:
                gen_kwargs["past_key_values"] = past_kv
            outputs = self.model.generate(**gen_kwargs)

        generated_ids = outputs.sequences[0, prompt_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # 始终开启：输出为空时警告
        if not text:
            import warnings as _warnings
            _warnings.warn(
                f"THOUGHTRELAY: generate() produced empty output (prompt_len={prompt_len}, "
                f"context={'yes' if context is not None else 'no'}). "
                "Check max_new_tokens and input prompt.",
                RuntimeWarning, stacklevel=2,
            )

        if _diagnostics is not None:
            _diagnostics.output_length = len(text)
            _diagnostics.output_empty = not text
            if _diagnostics.prompt_tokens == 0:
                _diagnostics.prompt_tokens = input_ids.shape[-1]
            if context is not None and _diagnostics.transfer_mode == "":
                _diagnostics.transfer_mode = "latent"

        return text

    # --- 跨模型 Rosetta Stone 投影 ---

    def _apply_rosetta_projection(
        self,
        source: "HuggingFaceConnector",
        context: THOUGHTRELAYContext,
        _diagnostics: Optional[Any] = None,
    ) -> THOUGHTRELAYContext:
        """将跨模型上下文投影到此模型的空间。

        处理：THOUGHTRELAYMap 查找/校准、质量门控、投影、KV-cache 预填充。
        返回一个新的 THOUGHTRELAYContext，其 model_hash == self._model_hash。
        """
        import torch

        if context.last_hidden_state is None:
            raise ValueError(
                "Cross-model generate() requires context with last_hidden_state. "
                "Use think() to produce the context (it captures the hidden state "
                "automatically)."
            )

        thoughtrelay_map = self._get_or_calibrate_map(source)

        # 建议性质量门控 — 记录警告但继续执行
        prompt_tokens = max(0, context.seq_len - context.num_steps)
        from ..rosetta.quality import assess_transfer
        quality = assess_transfer(prompt_tokens=prompt_tokens)
        if not quality.recommend_latent:
            logger.warning(
                "Quality gate recommends JSON fallback for this transfer: %s",
                quality.reason,
            )

        # 确定投影方法名称
        method = getattr(thoughtrelay_map, "method", None)
        method_name = method.name if hasattr(method, "name") else str(method or "")

        if _diagnostics is not None:
            _diagnostics.transfer_mode = "rosetta"
            _diagnostics.projection_method = method_name
            _diagnostics.quality_gate_passed = quality.recommend_latent
            _diagnostics.quality_gate_reason = quality.reason
            _diagnostics.prompt_tokens = prompt_tokens

        # 将源隐藏状态投影到目标嵌入空间
        use_metrics = _diagnostics is not None
        result = source.project_hidden_for_cross_model(
            context.last_hidden_state, thoughtrelay_map,
            return_metrics=use_metrics,
        )
        if use_metrics and isinstance(result, tuple):
            projected, proj_metrics = result
            if _diagnostics is not None and proj_metrics:
                _diagnostics.hidden_state_norm = float(proj_metrics["hidden_state_norm"].mean()) if "hidden_state_norm" in proj_metrics else None
                _diagnostics.nearest_cos_sim = float(proj_metrics["nearest_cos_sim"].mean()) if "nearest_cos_sim" in proj_metrics else None
        else:
            projected = result

        # 确保 [1, N, D_tgt] 形状用于 KV-cache 预填充
        if projected.dim() == 1:
            projected = projected.unsqueeze(0)
        if projected.dim() == 2:
            projected = projected.unsqueeze(0)

        # 用投影后的嵌入预填充此模型的 KV-cache
        embed_input = projected.to(self.device).to(self.model.dtype)
        embed_mask = torch.ones(
            (1, embed_input.shape[1]), dtype=torch.long, device=self.device,
        )
        with torch.no_grad():
            prime_out = self.model(
                inputs_embeds=embed_input,
                attention_mask=embed_mask,
                use_cache=True,
                return_dict=True,
            )

        return THOUGHTRELAYContext(
            past_key_values=prime_out.past_key_values,
            model_hash=self._model_hash,
            num_steps=context.num_steps,
            seq_len=embed_input.shape[1],
            model_family=self._identity.model_family,
            hidden_dim=self._identity.hidden_dim,
            num_layers=self._identity.num_layers,
        )

    def _get_or_calibrate_map(self, source: "HuggingFaceConnector") -> Any:
        """获取 source→self 的 THOUGHTRELAYMap，必要时进行校准。

        三级缓存：内存 → 磁盘注册表 → 校准（一次性）。
        """
        # 第 1 级：内存缓存
        cache_key = source._model_hash
        if cache_key in self._thoughtrelay_map_cache:
            return self._thoughtrelay_map_cache[cache_key]

        # 第 2 级：磁盘注册表（~/.thoughtrelay/maps/）
        from ..rosetta.registry import load_map
        thoughtrelay_map = load_map(
            source._model_hash, self._model_hash, device=self.device,
        )
        if thoughtrelay_map is not None:
            self._thoughtrelay_map_cache[cache_key] = thoughtrelay_map
            return thoughtrelay_map

        # 第 3 级：校准（自动保存到磁盘）
        from ..rosetta.calibrate import calibrate
        thoughtrelay_map = calibrate(
            source.model, self.model,
            source.tokenizer, self.tokenizer,
            device=self.device,
        )
        self._thoughtrelay_map_cache[cache_key] = thoughtrelay_map
        return thoughtrelay_map

    def project_hidden_for_cross_model(
        self, hidden_state: Any, thoughtrelay_map: Any, temperature: float = 1.0,
        return_metrics: bool = False,
    ) -> Any:
        """通过 Rosetta Stone 将源隐藏状态投影到目标嵌入空间。

        支持两种方法族：
        - vocab_mediated：使用共享词表作为桥梁（零学习参数）。
          source lm_head -> softmax -> target input embeddings。
        - vocab_overlap：跨系列变体 — 通过不同 tokenizer 之间的
          重叠 token 进行投影。

        参数:
            hidden_state: 来自此（源）模型的形状为 [..., D_src] 的张量。
            thoughtrelay_map: 包含 w_map、target_norm 和可选 bias 的 THOUGHTRELAYMap。
            temperature: vocab-mediated/overlap 投影的 softmax 温度。
                越低越尖锐（更接近 argmax），越高越柔和。默认 1.0。
                在 GSM8K 2-agent rosetta 上测试 0.3–2.0（Qwen 7B → Llama 3B，
                n=200, A100）：0.5 和 1.0 之间无显著差异；
                超过 1.0 的温度会降低准确率。标准 softmax (1.0)
                是正确的默认值。

        返回:
            形状为 [..., D_tgt] 的投影张量，适合通过 inputs_embeds
            注入目标模型。
        """
        import torch as _torch

        def _np_to_torch(arr):
            """将 numpy 投影结果转换回 torch 张量。"""
            if isinstance(arr, _torch.Tensor):
                return arr
            return _torch.from_numpy(arr).to(
                device=hidden_state.device, dtype=hidden_state.dtype,
            )

        from ..types import ProjectionMethod
        if thoughtrelay_map.method == ProjectionMethod.VOCAB_MEDIATED:
            from ..rosetta.project import vocabulary_mediated_projection
            source_lm_head = self.model.get_output_embeddings()
            if source_lm_head is None:
                source_lm_head = getattr(self.model, "lm_head", None)
            if source_lm_head is None or not hasattr(source_lm_head, "weight"):
                raise RealignmentError(
                    "Cannot get source output embeddings (lm_head) for "
                    "vocabulary-mediated projection."
                )
            result = vocabulary_mediated_projection(
                hidden_state,
                source_lm_head_weight=source_lm_head.weight,
                target_embed_weight=thoughtrelay_map.w_map,
                temperature=temperature,
                target_norm=thoughtrelay_map.target_norm,
                return_metrics=return_metrics,
            )
            if return_metrics:
                return _np_to_torch(result[0]), result[1]
            return _np_to_torch(result)
        elif thoughtrelay_map.method == ProjectionMethod.VOCAB_OVERLAP:
            from ..rosetta.project import vocab_overlap_projection
            source_lm_head = self.model.get_output_embeddings()
            if source_lm_head is None:
                source_lm_head = getattr(self.model, "lm_head", None)
            if source_lm_head is None or not hasattr(source_lm_head, "weight"):
                raise RealignmentError(
                    "Cannot get source output embeddings (lm_head) for "
                    "vocab-overlap projection."
                )
            result = vocab_overlap_projection(
                hidden_state,
                source_lm_head_weight=source_lm_head.weight,
                shared_target_embed_weight=thoughtrelay_map.w_map,
                src_indices=thoughtrelay_map.src_indices,
                temperature=temperature,
                target_norm=thoughtrelay_map.target_norm,
                return_metrics=return_metrics,
            )
            if return_metrics:
                return _np_to_torch(result[0]), result[1]
            return _np_to_torch(result)
        else:
            from ..rosetta.project import apply_cross_model_projection
            projected = apply_cross_model_projection(
                hidden_state, thoughtrelay_map.w_map, thoughtrelay_map.target_norm, thoughtrelay_map.bias
            )
            if return_metrics:
                return _np_to_torch(projected), {}
            return _np_to_torch(projected)
