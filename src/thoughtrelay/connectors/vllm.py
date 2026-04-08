"""THOUGHTRELAY 的 vLLM 引擎连接器。

封装 vLLM LLM 引擎以提供 EngineConnector 接口，
用于身份提取和文本生成。

隐式传输（think/generate with context）不受支持 —
vLLM 不暴露隐式步骤所需的隐藏状态访问。
使用 HuggingFaceConnector 进行隐式通信。

此连接器支持：
- 模型身份提取（从 vLLM 内部的 HF 配置）
- 分词
- 文本生成

需要 vllm — 使用延迟导入以使核心 SDK 在没有它的情况下也能工作。
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

from ..errors import EngineNotAvailableError
from ..handshake import compute_model_hash, extract_model_identity
from ..types import ModelIdentity
from .base import EngineConnector, _render_prompt


def _require_vllm():
    """检查 vllm 是否可用。"""
    try:
        import vllm
        return vllm
    except ImportError:
        raise EngineNotAvailableError(
            "vllm (requires vllm>=0.8.0). Install with: pip install thoughtrelay[vllm]"
        )


class VLLMConnector(EngineConnector):
    """vLLM 推理引擎（仅文本）的引擎连接器。

    通过 vLLM 提供模型身份提取和文本生成。
    隐式传输（think/generate with context）不受支持 —
    使用 HuggingFaceConnector 进行隐式通信。

    示例:
        >>> from vllm import LLM
        >>> engine = LLM(model="Qwen/Qwen2.5-7B-Instruct")
        >>> connector = VLLMConnector(engine=engine)
        >>> answer = connector.generate("Solve: 2+2")
    """

    def __init__(
        self,
        engine: Any = None,
        model_id: Optional[str] = None,
    ):
        """初始化 VLLMConnector。

        参数:
            engine: vLLM LLM 实例。
            model_id: 要加载的模型 ID（创建新的 LLM 实例）。
                提供 engine 或 model_id，不要同时提供两者。
        """
        warnings.warn(
            "VLLMConnector supports text-only generation. "
            "Latent transfer (think/generate with context) is not supported — "
            "use HuggingFaceConnector for latent communication.",
            stacklevel=2,
        )
        if engine is not None:
            self._engine = engine
        elif model_id is not None:
            vllm = _require_vllm()
            self._engine = vllm.LLM(model=model_id)
        else:
            raise ValueError("Provide either engine or model_id")

        # 从 vLLM 引擎提取 HF 配置
        self._hf_config = self._get_hf_config()
        self._config_dict = self._hf_config_to_dict()
        self._tokenizer = self._get_tokenizer()

        self._model_hash = compute_model_hash(self._config_dict)
        self._identity = extract_model_identity(
            self._config_dict, tokenizer=self._tokenizer
        )

    def _get_hf_config(self) -> Any:
        """从 vLLM 引擎提取 HuggingFace 配置。"""
        # vLLM >= 0.8: engine.llm_engine.model_config.hf_config
        if hasattr(self._engine, "llm_engine"):
            engine = self._engine.llm_engine
            if hasattr(engine, "model_config"):
                return engine.model_config.hf_config
        # vLLM 直接配置访问
        if hasattr(self._engine, "model_config"):
            return self._engine.model_config.hf_config
        # 回退：检查是否已经是配置类对象
        if hasattr(self._engine, "config"):
            return self._engine.config
        raise EngineNotAvailableError(
            "vllm (cannot extract HF config from engine)"
        )

    def _hf_config_to_dict(self) -> Dict[str, Any]:
        """将 HF 配置转换为字典。"""
        if hasattr(self._hf_config, "to_dict"):
            return self._hf_config.to_dict()
        if isinstance(self._hf_config, dict):
            return self._hf_config
        # 回退：提取已知字段
        return {
            "model_type": getattr(self._hf_config, "model_type", ""),
            "_name_or_path": getattr(self._hf_config, "_name_or_path", ""),
            "hidden_size": getattr(self._hf_config, "hidden_size", 0),
            "num_hidden_layers": getattr(self._hf_config, "num_hidden_layers", 0),
            "num_attention_heads": getattr(self._hf_config, "num_attention_heads", 0),
            "num_key_value_heads": getattr(
                self._hf_config, "num_key_value_heads",
                getattr(self._hf_config, "num_attention_heads", 0)
            ),
            "head_dim": getattr(self._hf_config, "head_dim", 0),
            "tie_word_embeddings": getattr(self._hf_config, "tie_word_embeddings", False),
        }

    def _get_tokenizer(self) -> Any:
        """从 vLLM 引擎获取 tokenizer。"""
        if hasattr(self._engine, "get_tokenizer"):
            return self._engine.get_tokenizer()
        if hasattr(self._engine, "llm_engine"):
            engine = self._engine.llm_engine
            if hasattr(engine, "get_tokenizer"):
                return engine.get_tokenizer()
            if hasattr(engine, "tokenizer"):
                tok = engine.tokenizer
                # vLLM 将 tokenizer 包装在 TokenizerGroup 中
                if hasattr(tok, "tokenizer"):
                    return tok.tokenizer
                return tok
        raise EngineNotAvailableError(
            "vllm (cannot extract tokenizer from engine)"
        )

    # ----- EngineConnector 接口 -----

    def get_model_identity(self) -> ModelIdentity:
        return self._identity

    def extract_hidden_state(
        self,
        input_ids: Any,
        attention_mask: Optional[Any] = None,
        past_key_values: Optional[Any] = None,
    ) -> Tuple[Any, Any, Any]:
        """vLLM 不支持 — 它是没有隐藏状态访问权限的推理引擎。

        异常:
            EngineNotAvailableError: 总是。vLLM 不暴露逐步隐藏状态。
        """
        raise EngineNotAvailableError(
            "vllm (extract_hidden_state not supported — vLLM is a serving engine "
            "that does not expose per-step hidden states. Use HuggingFaceConnector "
            "for hidden state extraction, or use KV-cache transfer via "
            "THOUGHTRELAYKVConnectorV1Dynamic plugin.)"
        )

    def inject_and_generate(
        self,
        inputs_embeds: Any,
        attention_mask: Optional[Any] = None,
        past_key_values: Optional[Any] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> Tuple[List[str], Any]:
        """通过 vLLM 的 prompt_embeds API 从注入的嵌入生成文本。

        使用 vLLM 的 prompt_embeds 功能（在 PR #24278 中合并）
        直接注入预计算的嵌入，绕过分词。

        参数:
            inputs_embeds: 嵌入张量 [batch, seq_len, hidden_dim]。
            attention_mask: 忽略（vLLM 内部处理掩码）。
            past_key_values: 忽略（vLLM 内部管理 KV-cache）。
            max_new_tokens: 最大生成 token 数。
            temperature: 采样温度。
            top_p: 核采样阈值。

        返回:
            (generated_text_list, None) 元组。
            past_key_values 始终为 None，因为 vLLM 管理自己的缓存。
        """
        _require_vllm()
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        # 构建 prompt_embeds 输入
        # vLLM 期望包含 "prompt_embeds" 键的字典列表
        batch_size = inputs_embeds.shape[0]
        inputs = [
            {"prompt_embeds": inputs_embeds[i]}
            for i in range(batch_size)
        ]

        outputs = self._engine.generate(inputs, sampling_params)

        texts = [output.outputs[0].text for output in outputs]
        return texts, None

    def get_embedding_weights(self) -> Tuple[Any, Any]:
        """获取输入和输出嵌入权重矩阵。

        从 safetensors 延迟加载嵌入权重，以避免二次加载完整模型。
        如果 safetensors 不可用，回退到从 vLLM 模型 worker 提取。

        返回:
            (input_embedding_weight, output_embedding_weight) 元组。
        """
        model_id = self._config_dict.get("_name_or_path", "")
        if not model_id:
            return None, None

        try:
            return self._load_embeddings_from_safetensors(model_id)
        except Exception:
            return self._load_embeddings_from_engine()

    def _load_embeddings_from_safetensors(self, model_id: str) -> Tuple[Any, Any]:
        """仅从 safetensors 加载嵌入层（避免完整模型加载）。"""
        from safetensors import safe_open

        from huggingface_hub import hf_hub_download

        # 跨模型系列的常见嵌入权重名称
        embed_names = [
            "model.embed_tokens.weight",
            "transformer.wte.weight",
            "gpt_neox.embed_in.weight",
        ]
        lm_head_names = [
            "lm_head.weight",
            "transformer.lm_head.weight",
        ]

        # 尝试查找 safetensors 索引或单文件
        try:
            index_path = hf_hub_download(model_id, "model.safetensors.index.json")
            import json
            with open(index_path) as f:
                index = json.load(f)
            weight_map = index.get("weight_map", {})
        except Exception:
            # 单文件模型
            weight_map = None

        input_embed = None
        output_embed = None

        if weight_map:
            for name in embed_names + lm_head_names:
                if name in weight_map:
                    shard = weight_map[name]
                    shard_path = hf_hub_download(model_id, shard)
                    with safe_open(shard_path, framework="pt") as f:
                        tensor = f.get_tensor(name)
                        if name in embed_names:
                            input_embed = tensor
                        else:
                            output_embed = tensor
        else:
            try:
                path = hf_hub_download(model_id, "model.safetensors")
                with safe_open(path, framework="pt") as f:
                    keys = f.keys()
                    for name in embed_names:
                        if name in keys:
                            input_embed = f.get_tensor(name)
                            break
                    for name in lm_head_names:
                        if name in keys:
                            output_embed = f.get_tensor(name)
                            break
            except Exception:
                raise  # 重新抛出 safetensor 加载失败，保留原始回溯信息

        # 对于绑定权重，output == input
        if output_embed is None and self._config_dict.get("tie_word_embeddings", False):
            output_embed = input_embed

        return input_embed, output_embed

    def _load_embeddings_from_engine(self) -> Tuple[Any, Any]:
        """回退：尝试从 vLLM 的模型 worker 提取嵌入。"""
        # 这是引擎内部的，可能不总是有效
        try:
            worker = self._engine.llm_engine.model_executor.driver_worker
            model = worker.model_runner.model
            input_embed = model.get_input_embeddings()
            output_embed = model.get_output_embeddings()
            return (
                input_embed.weight if input_embed else None,
                output_embed.weight if output_embed else None,
            )
        except (AttributeError, RuntimeError):
            return None, None

    def tokenize(self, text: str) -> Any:
        """将文本分词为 input ID。"""

        encoded = self._tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
        )
        return encoded["input_ids"]

    def needs_realignment(self) -> bool:
        """检查此模型是否需要对齐（权重未绑定）。"""
        return not self._config_dict.get("tie_word_embeddings", False)

    # ----- vLLM 特定方法 -----

    def generate_text(
        self,
        prompts: List[str],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> List[str]:
        """原生文本输入/文本输出生成（vLLM 的强项）。

        参数:
            prompts: 文本 prompt 列表。
            max_tokens: 每个响应的最大 token 数。
            temperature: 采样温度。
            top_p: 核采样阈值。

        返回:
            生成的文本字符串列表。
        """
        _require_vllm()
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        outputs = self._engine.generate(prompts, sampling_params)
        return [output.outputs[0].text for output in outputs]

    # --- 高层 API ---

    def generate(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        context: Optional[Any] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
        **kwargs: Any,
    ) -> str:
        """从 prompt 生成文本（仅文本，无隐式上下文）。

        参数:
            prompt: 字符串（包装为用户消息）或聊天消息列表。
            context: 不支持 — 如果提供则抛出 EngineNotAvailableError。
            max_new_tokens: 最大生成 token 数。
            temperature: 采样温度。
            top_p: 核采样阈值。
            do_sample: 是否使用采样。如果为 False，温度设为 0。

        返回:
            生成的文本字符串。

        异常:
            EngineNotAvailableError: 如果提供了 context。
        """
        if context is not None:
            raise EngineNotAvailableError(
                "vllm (generate() does not support latent context injection. "
                "vLLM does not expose the hidden state access needed for latent transfer. "
                "Use HuggingFaceConnector for latent communication.)"
            )

        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = prompt

        rendered = _render_prompt(self._tokenizer, messages)

        temp = temperature if do_sample else 0.0
        result = self.generate_text(
            [rendered], max_tokens=max_new_tokens, temperature=temp, top_p=top_p
        )
        return result[0]

    @property
    def engine(self) -> Any:
        """访问底层 vLLM 引擎。"""
        return self._engine
