"""THOUGHTRELAY 引擎连接器的抽象基类。

扩展策略
--------
新增到 ``EngineConnector`` 的方法将**始终**具有默认实现。
现有抽象方法不会被移除或更改签名。这保证了针对 v1.0 编写的
任何连接器都能在 v1.x 上无需修改地工作。

最小连接器
----------
最小连接器只需实现 ``get_model_identity()`` 并重写 ``generate()``。
所有其他方法都有具体的默认实现，会抛出带有描述性消息的
``NotImplementedError``。
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

from ..errors import EngineNotAvailableError
from ..types import ModelIdentity

# 引擎无关的张量类型别名。
# 运行时为 Any（torch 是可选的），但用于文档化意图。
TensorLike = Any
"""张量类对象：torch.Tensor、numpy.ndarray 或类似对象。"""

KVCache = Any
"""KV-cache：DynamicCache、(K, V) 元组的元组，或 None。"""


def _render_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    """使用 tokenizer 的聊天模板渲染聊天消息，带有回退机制。"""
    tpl = getattr(tokenizer, "chat_template", None)
    if tpl:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    segments = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        segments.append(f"<|{role}|>\n{content}\n</|{role}|>")
    segments.append("####")
    return "\n".join(segments)


def _tokenize_prompt(
    tokenizer: Any, prompt_text: str, device: str
) -> Tuple[Any, Any]:
    """对渲染后的 prompt 进行分词，返回 (input_ids, attention_mask)。"""
    encoded = tokenizer(
        prompt_text, return_tensors="pt", add_special_tokens=False
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        import torch

        attention_mask = torch.ones_like(input_ids)
    else:
        attention_mask = attention_mask.to(device)
    return input_ids, attention_mask


class EngineConnector(ABC):
    """模型推理后端的抽象接口。

    实现类封装特定引擎（HuggingFace、vLLM、llama.cpp、Ollama），
    为隐式通信提供统一接口。

    **扩展策略：** 新增到此类的方法将始终具有默认实现。
    子类只需实现 :meth:`get_model_identity` 并重写 :meth:`generate`。
    所有其他方法都有合理的默认值。

    **能力模型：** 在调用 :meth:`think` 之前检查 :attr:`can_think`。
    跨模型参数（``source=``、``cross_model=``）是连接器特定的，
    不属于此 ABC 的一部分。

    **工厂方法**是连接器特定的（``from_pretrained()``、``from_ollama()`` 等），
    不属于此接口的一部分。
    """

    @abstractmethod
    def get_model_identity(self) -> ModelIdentity:
        """提取模型身份用于握手。"""

    # --- 底层 API（可选 — 重写以支持具有张量访问权限的引擎）---

    def extract_hidden_state(
        self,
        input_ids: TensorLike,
        attention_mask: Optional[TensorLike] = None,
        past_key_values: Optional[KVCache] = None,
    ) -> Tuple[TensorLike, TensorLike, KVCache]:
        """运行前向传播并提取隐藏状态。

        参数:
            input_ids: Token ID 张量 [batch, seq_len]。
            attention_mask: 注意力掩码张量。
            past_key_values: 可选的先前轮次的 KV-cache。

        返回:
            (last_hidden_state, all_hidden_states, past_key_values) 元组。
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose raw hidden states. "
            "Use think() for latent context extraction."
        )

    def inject_and_generate(
        self,
        inputs_embeds: TensorLike,
        attention_mask: Optional[TensorLike] = None,
        past_key_values: Optional[KVCache] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> Tuple[Any, Any]:
        """从注入的嵌入生成文本。

        参数:
            inputs_embeds: 嵌入张量 [batch, seq_len, hidden_dim]。
            attention_mask: 注意力掩码张量。
            past_key_values: 可选的 KV-cache。
            max_new_tokens: 最大生成 token 数。
            temperature: 采样温度。
            top_p: 核采样阈值。

        返回:
            (generated_text_list, past_key_values) 元组。
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support embedding injection. "
            "Use generate(prompt, context=) instead."
        )

    def get_embedding_weights(self) -> Tuple[Optional[TensorLike], Optional[TensorLike]]:
        """获取输入和输出嵌入权重矩阵。

        返回:
            (input_embedding_weight, output_embedding_weight) 元组。
            不可用时返回 (None, None)。
        """
        return (None, None)

    def tokenize(self, text: str) -> Any:
        """将文本分词为 input ID。

        参数:
            text: 输入文本字符串。

        返回:
            Token ID（格式取决于连接器：torch.Tensor、list 等）。
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose tokenization."
        )

    def needs_realignment(self) -> bool:
        """检查此模型是否需要对齐（权重未绑定）。"""
        return False

    # --- 高层 API ---

    @property
    def can_think(self) -> bool:
        """此连接器是否支持隐式思考步骤 (think())。

        只有具有完整隐藏状态访问权限的连接器（例如 HuggingFaceConnector）
        返回 True。在调用 think() 之前检查此项。
        """
        return False

    def think(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        steps: int = 20,
        context: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        """通过思考步骤生成隐式上下文。

        执行 ``steps`` 次前向传播来构建 KV-cache，
        表示模型对 prompt 的内部推理过程，不产生任何文本输出。

        参数:
            prompt: 字符串（包装为用户消息）或聊天消息列表。
            steps: 隐式思考步数。
            context: 可选的先前 think() 调用产生的 THOUGHTRELAYContext，用于继续。
            **kwargs: 连接器特定选项。

        返回:
            包含累积 KV-cache 的 THOUGHTRELAYContext。

        异常:
            EngineNotAvailableError: 如果此连接器不支持隐式思考。
        """
        raise EngineNotAvailableError(
            f"{type(self).__name__} (think() is not supported. "
            "Latent thinking requires hidden state access. "
            "Use HuggingFaceConnector for latent communication, "
            "or check connector.can_think before calling.)"
        )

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
        """生成文本，可选地以隐式上下文为条件。

        参数:
            prompt: 字符串（包装为用户消息）或聊天消息列表。
            context: 可选的 think() 产生的 THOUGHTRELAYContext，用于条件生成。
            max_new_tokens: 最大生成 token 数。
            temperature: 采样温度。
            top_p: 核采样阈值。
            do_sample: 是否使用采样 (True) 或贪心解码 (False)。
            **kwargs: 连接器特定选项（例如 ``source=``、
                ``cross_model=`` 用于支持 Rosetta Stone 的连接器）。

        返回:
            生成的文本字符串。

        异常:
            NotImplementedError: 如果此连接器未实现。
        """
        raise NotImplementedError(
            f"generate() is not implemented by {type(self).__name__}. "
            "Subclasses should override this method."
        )
