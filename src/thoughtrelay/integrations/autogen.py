"""AutoGen integration for THOUGHTRELAY latent communication.

Provides ``THOUGHTRELAYChatCompletionClient``, an AutoGen ``ChatCompletionClient``
that uses THOUGHTRELAY's latent thinking under the hood.

Usage::

    from thoughtrelay.integrations.autogen import THOUGHTRELAYChatCompletionClient
    from autogen_agentchat.agents import AssistantAgent
    import thoughtrelay

    store = thoughtrelay.ContextStore(default_ttl=300)

    researcher = AssistantAgent(
        "researcher",
        model_client=THOUGHTRELAYChatCompletionClient(
            model="Qwen/Qwen2.5-7B-Instruct", role="think",
            store=store, store_key="task-1",
        ),
    )
    solver = AssistantAgent(
        "solver",
        model_client=THOUGHTRELAYChatCompletionClient(
            model="Qwen/Qwen2.5-7B-Instruct", role="generate",
            store=store, store_key="task-1",
        ),
    )

Requires: ``pip install autogen-core``
"""

import logging
from typing import Any, AsyncGenerator, Mapping, Optional, Sequence, Union

logger = logging.getLogger(__name__)

try:
    from autogen_core.models import (
        ChatCompletionClient,
        CreateResult,
        RequestUsage,
    )

    HAS_AUTOGEN = True
except ImportError:
    HAS_AUTOGEN = False


if HAS_AUTOGEN:

    class THOUGHTRELAYChatCompletionClient(ChatCompletionClient):
        """AutoGen ChatCompletionClient that uses THOUGHTRELAY latent thinking.

        Operates in two roles:

        - **think** (``role="think"``): Runs latent thinking steps and
          stores the context. Returns a short acknowledgment.

        - **generate** (``role="generate"``, default): Generates text,
          optionally using stored latent context from a prior think step.
        """

        def __init__(
            self,
            model: Optional[str] = None,
            connector: Optional[Any] = None,
            role: str = "generate",
            source_model: Optional[str] = None,
            source_connector: Optional[Any] = None,
            cross_model: bool = False,
            steps: int = 20,
            max_new_tokens: int = 512,
            temperature: float = 0.7,
            store: Optional[Any] = None,
            store_key: Optional[str] = None,
        ):
            self._thoughtrelay_model = model
            self._thoughtrelay_connector = connector
            self._thoughtrelay_role = role
            self._thoughtrelay_source_model = source_model
            self._thoughtrelay_source_connector = source_connector
            self._thoughtrelay_cross_model = cross_model
            self._thoughtrelay_steps = steps
            self._thoughtrelay_max_new_tokens = max_new_tokens
            self._thoughtrelay_temperature = temperature
            self._thoughtrelay_store = store
            self._thoughtrelay_store_key = store_key
            self._total_usage = RequestUsage(prompt_tokens=0, completion_tokens=0)

        async def create(
            self,
            messages: Sequence[Any],
            *,
            tools: Sequence[Any] = [],
            tool_choice: Any = "auto",
            json_output: Optional[Any] = None,
            extra_create_args: Mapping[str, Any] = {},
            cancellation_token: Optional[Any] = None,
        ) -> CreateResult:
            import thoughtrelay

            # Extract prompt from the last message
            prompt = self._extract_prompt(messages)

            if self._thoughtrelay_role == "think":
                context = thoughtrelay.think(
                    prompt,
                    model=self._thoughtrelay_connector or self._thoughtrelay_model,
                    steps=self._thoughtrelay_steps,
                )
                if self._thoughtrelay_store is not None and self._thoughtrelay_store_key:
                    ctx = context.context if hasattr(context, "context") else context
                    self._thoughtrelay_store.store(self._thoughtrelay_store_key, ctx)
                text = f"[THOUGHTRELAY: {self._thoughtrelay_steps} latent steps completed]"
            else:
                context = None
                if self._thoughtrelay_store is not None and self._thoughtrelay_store_key:
                    context = self._thoughtrelay_store.get(self._thoughtrelay_store_key)

                text = thoughtrelay.generate(
                    prompt,
                    model=self._thoughtrelay_connector or self._thoughtrelay_model,
                    source_model=self._thoughtrelay_source_connector or self._thoughtrelay_source_model,
                    cross_model=self._thoughtrelay_cross_model,
                    steps=self._thoughtrelay_steps,
                    context=context,
                    store=self._thoughtrelay_store,
                    store_key=self._thoughtrelay_store_key,
                    max_new_tokens=self._thoughtrelay_max_new_tokens,
                    temperature=self._thoughtrelay_temperature,
                )

            return CreateResult(
                finish_reason="stop",
                content=text,
                usage=RequestUsage(prompt_tokens=0, completion_tokens=0),
                cached=False,
            )

        async def create_stream(
            self,
            messages: Sequence[Any],
            *,
            tools: Sequence[Any] = [],
            tool_choice: Any = "auto",
            json_output: Optional[Any] = None,
            extra_create_args: Mapping[str, Any] = {},
            cancellation_token: Optional[Any] = None,
        ) -> AsyncGenerator[Union[str, CreateResult], None]:
            # No streaming support — yield full result
            result = await self.create(
                messages,
                tools=tools,
                tool_choice=tool_choice,
                json_output=json_output,
                extra_create_args=extra_create_args,
                cancellation_token=cancellation_token,
            )
            yield result

        def count_tokens(
            self, messages: Sequence[Any], *, tools: Sequence[Any] = [],
        ) -> int:
            return sum(len(str(getattr(m, "content", m))) for m in messages) // 4

        def remaining_tokens(
            self, messages: Sequence[Any], *, tools: Sequence[Any] = [],
        ) -> int:
            return 32768 - self.count_tokens(messages, tools=tools)

        def actual_usage(self) -> RequestUsage:
            return self._total_usage

        def total_usage(self) -> RequestUsage:
            return self._total_usage

        @property
        def capabilities(self) -> Any:
            from autogen_core.models import ModelCapabilities
            return ModelCapabilities(
                vision=False,
                function_calling=False,
                json_output=False,
            )

        @property
        def model_info(self) -> Any:
            from autogen_core.models import ModelInfo, ModelFamily
            return ModelInfo(
                vision=False,
                function_calling=False,
                json_output=False,
                family=ModelFamily.UNKNOWN,
                structured_output=False,
            )

        async def close(self) -> None:
            pass

        def _extract_prompt(self, messages: Sequence[Any]) -> str:
            """Extract the last message's content as a prompt string."""
            if not messages:
                return ""
            last = messages[-1]
            if isinstance(last, str):
                return last
            content = getattr(last, "content", None)
            if isinstance(content, str):
                return content
            return str(last)

        @classmethod
        def _from_config(cls, config: Mapping[str, Any]) -> "THOUGHTRELAYChatCompletionClient":
            return cls(**config)

        def _to_config(self) -> Mapping[str, Any]:
            return {
                "model": self._thoughtrelay_model,
                "role": self._thoughtrelay_role,
                "steps": self._thoughtrelay_steps,
            }

else:

    class THOUGHTRELAYChatCompletionClient:  # type: ignore[no-redef]
        """Stub when autogen-core is not installed."""

        def __init__(self, **kwargs: Any):
            raise ImportError(
                "THOUGHTRELAYChatCompletionClient requires autogen-core. "
                "Install it with: pip install autogen-core"
            )
