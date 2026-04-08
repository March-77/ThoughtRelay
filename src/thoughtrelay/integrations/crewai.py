"""CrewAI integration for THOUGHTRELAY latent communication.

Provides ``THOUGHTRELAYLLM``, a CrewAI ``BaseLLM`` that uses THOUGHTRELAY's latent
thinking under the hood.

Usage::

    from thoughtrelay.integrations.crewai import THOUGHTRELAYLLM
    from crewai import Agent, Task, Crew
    import thoughtrelay

    store = thoughtrelay.ContextStore(default_ttl=300)

    researcher = Agent(
        role="Researcher",
        goal="Analyze math problems",
        llm=THOUGHTRELAYLLM(model="Qwen/Qwen2.5-7B-Instruct", role="think",
                    store=store, store_key="task-1"),
    )
    solver = Agent(
        role="Solver",
        goal="Solve math problems step by step",
        llm=THOUGHTRELAYLLM(model="Qwen/Qwen2.5-7B-Instruct", role="generate",
                    store=store, store_key="task-1"),
    )

Requires: ``pip install crewai``
"""

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from crewai.llm import BaseLLM

    HAS_CREWAI = True
except ImportError:
    HAS_CREWAI = False


if HAS_CREWAI:

    class THOUGHTRELAYLLM(BaseLLM):
        """CrewAI LLM that uses THOUGHTRELAY latent thinking.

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

        @property
        def provider(self) -> str:
            return "thoughtrelay"

        @property
        def is_litellm(self) -> bool:
            return False

        def call(
            self,
            messages: Any,
            tools: Any = None,
            callbacks: Any = None,
            available_functions: Any = None,
            from_task: Any = None,
            from_agent: Any = None,
            response_model: Any = None,
        ) -> str:
            import thoughtrelay

            # Extract prompt from messages
            if isinstance(messages, str):
                prompt = messages
            elif isinstance(messages, list) and messages:
                # CrewAI messages are dicts or LLMMessage objects
                last = messages[-1]
                if isinstance(last, dict):
                    prompt = last.get("content", str(last))
                elif hasattr(last, "content"):
                    prompt = last.content
                else:
                    prompt = str(last)
            else:
                prompt = str(messages)

            if self._thoughtrelay_role == "think":
                context = thoughtrelay.think(
                    prompt,
                    model=self._thoughtrelay_connector or self._thoughtrelay_model,
                    steps=self._thoughtrelay_steps,
                )
                if self._thoughtrelay_store is not None and self._thoughtrelay_store_key:
                    ctx = context.context if hasattr(context, "context") else context
                    self._thoughtrelay_store.store(self._thoughtrelay_store_key, ctx)
                return f"[THOUGHTRELAY: {self._thoughtrelay_steps} latent steps completed]"

            else:
                context = None
                if self._thoughtrelay_store is not None and self._thoughtrelay_store_key:
                    context = self._thoughtrelay_store.get(self._thoughtrelay_store_key)

                result = thoughtrelay.generate(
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
                return result

        def supports_stop_words(self) -> bool:
            return False

        def supports_multimodal(self) -> bool:
            return False

        def get_context_window_size(self) -> int:
            return 32768

        def get_token_usage_summary(self) -> str:
            return ""

else:

    class THOUGHTRELAYLLM:  # type: ignore[no-redef]
        """Stub when crewai is not installed."""

        def __init__(self, **kwargs: Any):
            raise ImportError(
                "THOUGHTRELAYLLM requires crewai. "
                "Install it with: pip install crewai"
            )
