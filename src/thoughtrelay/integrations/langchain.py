"""THOUGHTRELAY 隐式通信的 LangChain 集成。

提供 ``ChatTHOUGHTRELAY``，一个 LangChain ``BaseChatModel``，
在底层使用 THOUGHTRELAY 的隐式思考。
智能体交换隐藏状态上下文而非文本，在相同或更好的准确率下
实现 14-78% 的 token 节省。

基本用法::

    from thoughtrelay.integrations.langchain import ChatTHOUGHTRELAY

    llm = ChatTHOUGHTRELAY(model="Qwen/Qwen2.5-7B-Instruct")
    result = llm.invoke("Solve step by step: 24 * 17 + 3")

多智能体与隐式上下文::

    from thoughtrelay.integrations.langchain import ChatTHOUGHTRELAY
    import thoughtrelay

    store = thoughtrelay.ContextStore(default_ttl=300)
    researcher = ChatTHOUGHTRELAY(model="Qwen/Qwen2.5-7B-Instruct", role="think",
                         store=store, store_key="task-1")
    solver = ChatTHOUGHTRELAY(model="Qwen/Qwen2.5-7B-Instruct", role="generate",
                     store=store, store_key="task-1")

    # 在 LangGraph 工作流中:
    researcher.invoke("Analyze this math problem: 24 * 17 + 3")
    answer = solver.invoke("Solve step by step: 24 * 17 + 3")

使用任意连接器（例如 Ollama）::

    from thoughtrelay import OllamaConnector
    conn = OllamaConnector.from_ollama("qwen2.5:7b")
    researcher = ChatTHOUGHTRELAY(connector=conn, role="think",
                         store=store, store_key="task-1")
    solver = ChatTHOUGHTRELAY(connector=conn, role="generate",
                     store=store, store_key="task-1")

跨模型::

    researcher = ChatTHOUGHTRELAY(model="Qwen/Qwen2.5-7B-Instruct", role="think",
                         store=store, store_key="task-1")
    solver = ChatTHOUGHTRELAY(model="Qwen/Qwen2.5-1.5B-Instruct", role="generate",
                     source_model="Qwen/Qwen2.5-7B-Instruct",
                     cross_model=True, store=store, store_key="task-1")

需要: ``pip install langchain-core>=1.0``
"""

import logging
from typing import Any, Iterator, List, Optional

logger = logging.getLogger(__name__)

try:
    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False


def _messages_to_prompt(messages: List[Any]) -> str:
    """将 LangChain 消息转换为单个 prompt 字符串。

    用角色前缀拼接消息内容。对于单消息输入
    （常见情况），直接返回内容。
    """
    if len(messages) == 1:
        return messages[0].content

    parts = []
    for msg in messages:
        role = getattr(msg, "type", "human")
        if role == "system":
            parts.append(msg.content)
        elif role == "human":
            parts.append(f"User: {msg.content}")
        elif role == "ai":
            parts.append(f"Assistant: {msg.content}")
        else:
            parts.append(msg.content)
    return "\n".join(parts)


if HAS_LANGCHAIN:

    class ChatTHOUGHTRELAY(BaseChatModel):
        """使用 THOUGHTRELAY 隐式思考的 LangChain 聊天模型。

        以两种角色运行：

        - **think**（``role="think"``）：运行隐式思考步骤并
          存储上下文。返回简短的确认（非完整生成）。
          用于研究者/分析智能体。

        - **generate**（``role="generate"``，默认）：生成文本，
          可选地使用先前 think 步骤存储的隐式上下文。
          用于求解器/编写智能体。

        当未提供 store 时，作为标准模型运行
        （通过 ``thoughtrelay.generate()`` 在一次调用中 think + generate）。
        """

        model: Optional[str] = None
        """模型名称（例如 'Qwen/Qwen2.5-7B-Instruct' 或 'qwen2.5:7b'）。
        提供 ``connector`` 时忽略。"""

        connector: Optional[Any] = None
        """EngineConnector 实例（例如 OllamaConnector）。提供时，
        ``model`` 在连接器创建时被忽略。"""

        role: str = "generate"
        """智能体角色：'think'（存储上下文）或 'generate'（使用上下文）。"""

        source_model: Optional[str] = None
        """跨模型 Rosetta Stone 的源模型（例如研究者的模型）。"""

        source_connector: Optional[Any] = None
        """跨模型投影中源模型的 EngineConnector。"""

        cross_model: bool = False
        """启用跨模型 Rosetta Stone 投影。"""

        steps: int = 20
        """隐式思考步数。"""

        max_new_tokens: int = 512
        """最大生成 token 数。"""

        temperature: float = 0.7
        """采样温度。"""

        store: Optional[Any] = None
        """THOUGHTRELAY ContextStore，用于在智能体间共享隐式上下文。"""

        store_key: Optional[str] = None
        """在 ContextStore 中存储/检索上下文的 key。"""

        class Config:
            arbitrary_types_allowed = True

        @property
        def _llm_type(self) -> str:
            return "thoughtrelay"

        @property
        def _identifying_params(self) -> dict:
            return {
                "model": self.model,
                "role": self.role,
                "steps": self.steps,
                "cross_model": self.cross_model,
            }

        def _generate(
            self,
            messages: List[BaseMessage],
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            import thoughtrelay

            prompt = _messages_to_prompt(messages)

            if self.role == "think":
                # 仅思考：运行隐式步骤，存储上下文，返回确认
                context = thoughtrelay.think(
                    prompt,
                    model=self.connector or self.model,
                    steps=self.steps,
                )

                # 存储 THOUGHTRELAYContext（解包 ThinkResult）
                if self.store is not None and self.store_key:
                    ctx = context.context if hasattr(context, "context") else context
                    self.store.store(self.store_key, ctx)

                text = f"[THOUGHTRELAY: {self.steps} latent steps completed]"
                message = AIMessage(
                    content=text,
                    additional_kwargs={"thoughtrelay_role": "think", "thoughtrelay_steps": self.steps},
                )

            else:
                # 生成：可选加载上下文，然后生成文本
                context = None
                if self.store is not None and self.store_key:
                    context = self.store.get(self.store_key)

                text = thoughtrelay.generate(
                    prompt,
                    model=self.connector or self.model,
                    source_model=self.source_connector or self.source_model,
                    cross_model=self.cross_model,
                    steps=self.steps,
                    context=context,
                    store=self.store,
                    store_key=self.store_key,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                )

                message = AIMessage(
                    content=text,
                    additional_kwargs={"thoughtrelay_role": "generate"},
                )

            generation = ChatGeneration(message=message)
            return ChatResult(generations=[generation])

        def _stream(
            self,
            messages: List[BaseMessage],
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> Iterator[ChatGenerationChunk]:
            # THOUGHTRELAY 不支持流式 — 生成完整响应
            result = self._generate(messages, stop, run_manager, **kwargs)
            text = result.generations[0].message.content
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=text),
            )

else:

    class ChatTHOUGHTRELAY:  # type: ignore[no-redef]
        """未安装 langchain-core 时的桩。"""

        def __init__(self, **kwargs: Any):
            raise ImportError(
                "ChatTHOUGHTRELAY requires langchain-core. "
                "Install it with: pip install langchain-core>=1.0"
            )
