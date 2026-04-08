"""Easy API：thoughtrelay.think() 和 thoughtrelay.generate()。

    import thoughtrelay

    # 使用任意连接器（Ollama、llama.cpp 等）
    from thoughtrelay import OllamaConnector
    conn = OllamaConnector.from_ollama("qwen2.5:7b")
    context = thoughtrelay.think("Analyze this", model=conn)
    answer = thoughtrelay.generate("Solve it", model=conn, context=context)

    # 使用 HuggingFace 模型名称（自动创建连接器）
    context = thoughtrelay.think("Analyze this", model="Qwen/Qwen2.5-7B-Instruct")
    answer = thoughtrelay.generate("Solve it", model="Qwen/Qwen2.5-7B-Instruct", context=context)

    # 或者一次调用完成
    answer = thoughtrelay.generate("Analyze and solve: 24*17+3", model=conn)

高级用法（直接使用连接器）：
    connector = thoughtrelay.HuggingFaceConnector.from_pretrained("Qwen/...")
    context = connector.think("...", steps=20)
    answer = connector.generate("...", context=context)

异步变体（``thoughtrelay.athink()`` / ``thoughtrelay.agenerate()``）计划
在未来版本中提供。
"""

import logging
import time as _time
import threading
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

if TYPE_CHECKING:
    from .connectors.base import EngineConnector
    from .context import THOUGHTRELAYContext
    from .context_store import ContextStore
    from .metrics import DebugConfig
    from .results import InspectResult

from .results import GenerateResult, ThinkResult

logger = logging.getLogger(__name__)

# 模型规范的类型别名：名称（str）或预构建的连接器。
ModelSpec = Union[str, "EngineConnector"]
"""模型说明符：HuggingFace 模型名称（str）或 EngineConnector 实例。"""


# ---------------------------------------------------------------------------
# 连接器缓存
# ---------------------------------------------------------------------------

_connector_cache: Dict[str, Any] = {}
_connector_lock = threading.Lock()


def _get_or_create_connector(model_name: str) -> Any:
    """获取或创建缓存的 HuggingFaceConnector。

    当 ``model=`` 接收到字符串时调用。连接器按名称缓存，
    以便重复调用复用同一实例。始终创建 HuggingFaceConnector
    （需要 ``thoughtrelay[hf]``）。
    """
    with _connector_lock:
        if model_name in _connector_cache:
            return _connector_cache[model_name]

    from .connectors.huggingface import HuggingFaceConnector

    connector = HuggingFaceConnector.from_pretrained(model_name)

    with _connector_lock:
        _connector_cache[model_name] = connector
    return connector


def clear_cache() -> None:
    """释放缓存的连接器以回收内存。"""
    with _connector_lock:
        _connector_cache.clear()


def _resolve_model(model: Any) -> Any:
    """将模型说明符解析为连接器实例。

    - ``str``：自动创建并缓存 HuggingFaceConnector（需要 thoughtrelay[hf]）。
    - ``EngineConnector``：原样返回（调用方管理生命周期）。
    """
    if isinstance(model, str):
        return _get_or_create_connector(model)
    from .connectors.base import EngineConnector
    if isinstance(model, EngineConnector):
        return model
    from .errors import ConfigurationError
    raise ConfigurationError(
        f"model= 必须是模型名称（str）或 EngineConnector 实例，"
        f"收到 {type(model).__name__}"
    )


def _resolve_model_label(model: Any) -> str:
    """为指标和日志生成人类可读的模型标签。"""
    if model is None:
        return "unknown"
    if isinstance(model, str):
        return model
    try:
        identity = model.get_model_identity()
        if identity and identity.model_id:
            return identity.model_id
    except Exception:
        pass
    return type(model).__name__


# ---------------------------------------------------------------------------
# think()
# ---------------------------------------------------------------------------


def think(
    prompt: str,
    *,
    model: Optional[ModelSpec] = None,
    steps: int = 20,
    context: Optional["THOUGHTRELAYContext"] = None,
    collect_metrics: bool = False,
    debug_config: Optional["DebugConfig"] = None,
) -> ThinkResult:
    """对提示词运行潜在思考步骤。

    返回一个包装了 THOUGHTRELAYContext 的 :class:`ThinkResult`。
    属性访问委托给上下文，因此 ``result.past_key_values`` 可用。
    支持元组解包以保持向后兼容::

        context, metrics = thoughtrelay.think(..., collect_metrics=True)

    示例::

        # 使用连接器（任意后端）
        from thoughtrelay import OllamaConnector
        conn = OllamaConnector.from_ollama("qwen2.5:7b")
        result = thoughtrelay.think("Analyze this", model=conn)

        # 使用模型名称（自动创建 HuggingFace 后端）
        result = thoughtrelay.think("Analyze this", model="Qwen/Qwen2.5-7B-Instruct")

    参数:
        prompt: 要思考的文本提示词。
        model: 模型名称（str，自动创建 HuggingFaceConnector）或
            :class:`EngineConnector` 实例（任意后端）。
        steps: 潜在思考步数。默认 20。
        context: 先前的 THOUGHTRELAYContext 或 ThinkResult，用于继续思考。
        collect_metrics: 如果为 True，填充 ``result.metrics``。
        debug_config: 通过 ``DebugConfig`` 启用调试诊断。
            隐含 ``collect_metrics=True``。

    返回:
        包装了 THOUGHTRELAYContext 和可选指标的 ThinkResult。
    """
    t_start = _time.perf_counter()

    from .errors import ConfigurationError

    if not isinstance(prompt, str):
        raise ConfigurationError(f"think() prompt must be str, got {type(prompt).__name__}")
    if not prompt:
        raise ConfigurationError("think() requires a non-empty prompt string")
    if model is None:
        raise ConfigurationError("think() requires model= (str or EngineConnector)")

    if debug_config is not None:
        collect_metrics = True

    # 解包 ThinkResult（如果作为 context 传入，向后兼容）
    if isinstance(context, ThinkResult):
        context = context.context

    model_label = _resolve_model_label(model)
    resolved = _resolve_model(model)

    if not getattr(resolved, "can_think", False):
        raise ConfigurationError(
            f"{type(resolved).__name__} does not support latent thinking "
            f"(can_think=False). Use a connector with think() support "
            f"(HuggingFaceConnector, LlamaCppConnector, OllamaConnector)."
        )

    diagnostics = None
    if debug_config is not None:
        from .metrics import TransferDiagnostics
        diagnostics = TransferDiagnostics(target_model=model_label)

    t_think = _time.perf_counter()
    thoughtrelay_context = resolved.think(
        prompt, steps=steps, context=context,
        _diagnostics=diagnostics,
    )
    think_duration = _time.perf_counter() - t_think

    if diagnostics is not None:
        logger.info("think() debug: %s", diagnostics.summary())

    logger.info(
        "think() model=%s steps=%d duration=%.3fs",
        model_label, steps, think_duration,
    )

    metrics = None
    if collect_metrics:
        from .metrics import ThinkMetrics

        metrics = ThinkMetrics(
            model=model_label,
            steps=steps,
            has_prior_context=context is not None,
            duration_s=_time.perf_counter() - t_start,
            think_duration_s=think_duration,
            diagnostics=diagnostics,
        )

    return ThinkResult(thoughtrelay_context, metrics)


# ---------------------------------------------------------------------------
# generate()
# ---------------------------------------------------------------------------


def generate(
    prompt: str = "",
    *,
    model: Optional[ModelSpec] = None,
    source_model: Optional[ModelSpec] = None,
    cross_model: bool = False,
    steps: int = 20,
    context: Optional["THOUGHTRELAYContext"] = None,
    store: Optional["ContextStore"] = None,
    store_key: Optional[str] = None,
    prior_key: Optional[str] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    collect_metrics: bool = False,
    debug_config: Optional["DebugConfig"] = None,
    # 已废弃 — 使用 ``prompt`` 代替
    content: Optional[str] = None,
) -> GenerateResult:
    """对提示词进行思考，可选地存储/获取上下文，并生成文本。

    使用连接器::

        from thoughtrelay import OllamaConnector
        conn = OllamaConnector.from_ollama("qwen2.5:7b")
        text = thoughtrelay.generate("Solve: 2+2", model=conn)

    使用模型名称::

        text = thoughtrelay.generate("Solve: 2+2", model="Qwen/Qwen2.5-7B-Instruct")

    跨模型::

        text = thoughtrelay.generate("Solve: 2+2", model=target_conn,
                            source_model=source_conn, cross_model=True)

    使用上下文存储实现多轮对话::

        text = thoughtrelay.generate("Solve: 2+2", model=conn, store=store,
                            store_key="agent-a")

    参数:
        prompt: 提示词文本。
        model: 模型名称（str，自动创建 HuggingFaceConnector）或
            :class:`EngineConnector` 实例（任意后端）。
        source_model: 用于跨模型投影的源模型。接受与 ``model`` 相同的类型。
        cross_model: 必须为 True 才能启用跨模型投影。
            跨模型（Rosetta Stone）是实验性功能——准确性因任务类型而异
            （结构化任务如数学/代码效果好，理解类任务可能下降）。默认 False。
        steps: 潜在思考步数。默认 20。设为 0 表示不使用潜在上下文的
            纯文本生成。
        context: 用于继续思考的先前的 THOUGHTRELAYContext。
        store: 用于自动上下文管理的 ``ContextStore`` 实例。
        store_key: 思考后在此键下存储上下文。
        prior_key: 在存储中从此键下获取先前的上下文。
        max_new_tokens: 生成的最大 token 数。
        temperature: 采样温度。
        collect_metrics: 如果为 True，填充 ``result.metrics`` 为
            ``GenerateMetrics`` 实例。
        debug_config: 通过 ``DebugConfig`` 启用调试诊断。
            隐含 ``collect_metrics=True``。
        content: **已废弃。** 请使用 ``prompt``。将在 v2.0 中移除。

    返回:
        GenerateResult（str 的子类）。通过 ``result.metrics`` 访问指标
        （``collect_metrics=False`` 时为 None）。
    """
    # 处理已废弃的 content= 参数
    if content is not None:
        import warnings as _w
        _w.warn(
            "generate(content=...) is deprecated, use generate(prompt=...) instead. "
            "The 'content' parameter will be removed in v2.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        if prompt:
            from .errors import ConfigurationError
            raise ConfigurationError("Cannot pass both 'prompt' and 'content' to generate()")
        prompt = content
    from .errors import ConfigurationError

    if not isinstance(prompt, str):
        raise ConfigurationError(f"generate() prompt must be str, got {type(prompt).__name__}")
    if not prompt:
        raise ConfigurationError("generate() requires a non-empty prompt string")
    if model is None:
        raise ConfigurationError("generate() requires model= (str or EngineConnector)")

    t_start = _time.perf_counter()
    if (store_key is not None or prior_key is not None) and store is None:
        raise ConfigurationError("store_key/prior_key require store= (pass a ContextStore)")

    if debug_config is not None:
        collect_metrics = True

    # 解包 ThinkResult（如果作为 context 传入，向后兼容）
    if isinstance(context, ThinkResult):
        context = context.context

    model_label = _resolve_model_label(model)
    source_label = _resolve_model_label(source_model) if source_model is not None else None

    diagnostics = None
    if debug_config is not None:
        from .metrics import TransferDiagnostics
        diagnostics = TransferDiagnostics(
            target_model=model_label,
            source_model=source_label,
        )

    # 跨模型路径：在源模型上思考，投影到目标模型
    if source_model is not None and not cross_model:
        import warnings as _warnings
        _warnings.warn(
            "Cross-model projection (Rosetta Stone) is experimental. "
            "Falling back to text-only generation on the target model. "
            "Pass cross_model=True to thoughtrelay.generate() to enable cross-model "
            "latent transfer. Accuracy varies by task: structured tasks "
            "(math, code) work well, comprehension tasks may degrade. "
            "See docs/BENCHMARKS.md for details.",
            UserWarning,
            stacklevel=2,
        )
        source_model = None
        if diagnostics is not None:
            diagnostics.source_model = None

    if source_model is not None:
        resolved_source = _resolve_model(source_model)
        resolved_target = _resolve_model(model)

        # 验证源模型支持思考（仅在未提供上下文时需要）
        if steps > 0 and context is None and not getattr(resolved_source, "can_think", False):
            raise ConfigurationError(
                f"{type(resolved_source).__name__} does not support latent thinking "
                f"(can_think=False). Use a source that supports think(), "
                f"or provide context= from a prior think() call."
            )

        # 从存储中获取先前的上下文
        if prior_key is not None and store is not None:
            prior = store.get(prior_key)
            if prior is not None:
                context = prior

        # 使用调用方提供的上下文，或通过思考创建一个
        t_think = _time.perf_counter()
        if context is not None:
            source_context = context
        elif steps > 0:
            source_context = resolved_source.think(
                prompt, steps=steps,
                _diagnostics=diagnostics,
            )
        else:
            source_context = None
        think_duration = _time.perf_counter() - t_think

        # 存储上下文
        stored = False
        if store_key is not None and store is not None and source_context is not None:
            store.store(store_key, source_context)
            stored = True

        t_gen = _time.perf_counter()
        text = resolved_target.generate(
            prompt,
            context=source_context,
            source=resolved_source,
            cross_model=True,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            _diagnostics=diagnostics,
        )
        generate_duration = _time.perf_counter() - t_gen

        logger.info(
            "generate() cross-model %s→%s think=%.3fs generate=%.3fs total=%.3fs",
            source_label, model_label, think_duration, generate_duration,
            _time.perf_counter() - t_start,
        )

        # 对比模式
        if debug_config is not None and debug_config.compare:
            _run_compare(diagnostics, resolved_target, prompt, text,
                         max_new_tokens, temperature)

        if diagnostics is not None:
            logger.info("generate() debug: %s", diagnostics.summary())

        metrics = None
        if collect_metrics:
            from .metrics import GenerateMetrics

            metrics = GenerateMetrics(
                model=model_label,
                steps=steps,
                has_prior_context=context is not None,
                stored=stored,
                duration_s=_time.perf_counter() - t_start,
                think_duration_s=think_duration,
                generate_duration_s=generate_duration,
                diagnostics=diagnostics,
            )

        return GenerateResult(text, metrics=metrics)

    # 同模型路径
    resolved = _resolve_model(model)

    # 验证请求潜在步骤时是否支持思考
    if steps > 0 and not getattr(resolved, "can_think", False):
        raise ConfigurationError(
            f"{type(resolved).__name__} does not support latent thinking "
            f"(can_think=False). Either pass steps=0 for text-only generation, "
            f"or use a connector that supports think() "
            f"(HuggingFaceConnector, LlamaCppConnector, OllamaConnector)."
        )

    # 从存储中获取先前的上下文
    if prior_key is not None and store is not None:
        prior = store.get(prior_key)
        if prior is not None:
            context = prior

    # 思考 — 直接调用连接器以共享同一个诊断对象
    t_think = _time.perf_counter()
    if steps > 0:
        thoughtrelay_context = resolved.think(
            prompt, steps=steps, context=context,
            _diagnostics=diagnostics,
        )
    else:
        thoughtrelay_context = context
    think_duration = _time.perf_counter() - t_think

    # 存储上下文
    stored = False
    if store_key is not None and store is not None and thoughtrelay_context is not None:
        store.store(store_key, thoughtrelay_context)
        stored = True

    # 生成文本（连接器已在上方获取）
    t_gen = _time.perf_counter()
    text = resolved.generate(
        prompt,
        context=thoughtrelay_context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        _diagnostics=diagnostics,
    )
    generate_duration = _time.perf_counter() - t_gen

    logger.debug(
        "generate() model=%s steps=%d stored=%s prior=%s",
        model_label, steps, store_key, prior_key,
    )
    logger.info(
        "generate() think=%.3fs generate=%.3fs total=%.3fs",
        think_duration, generate_duration, _time.perf_counter() - t_start,
    )

    # 对比模式
    if debug_config is not None and debug_config.compare:
        _run_compare(diagnostics, resolved, prompt, text, max_new_tokens, temperature)

    if diagnostics is not None:
        logger.info("generate() debug: %s", diagnostics.summary())

    metrics = None
    if collect_metrics:
        from .metrics import GenerateMetrics

        metrics = GenerateMetrics(
            model=model_label,
            steps=steps,
            has_prior_context=context is not None,
            stored=stored,
            duration_s=_time.perf_counter() - t_start,
            think_duration_s=think_duration,
            generate_duration_s=generate_duration,
            diagnostics=diagnostics,
        )

    return GenerateResult(text, metrics=metrics)


def _run_compare(
    diagnostics: Optional[Any],
    connector: Any,
    prompt: str,
    latent_output: str,
    max_new_tokens: int,
    temperature: float,
) -> None:
    """生成纯文本基线并与潜在输出进行对比。"""
    if diagnostics is None:
        return
    try:
        baseline = connector.generate(
            prompt,
            context=None,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        diagnostics.text_baseline_output = baseline
        diagnostics.text_overlap = _compute_word_overlap(latent_output, baseline)
    except Exception as exc:
        logger.warning("compare mode: text baseline generation failed: %s", exc)
        diagnostics.warnings.append(f"compare baseline failed: {exc}")


def _compute_word_overlap(a: str, b: str) -> float:
    """返回两个字符串之间的词汇重叠比率（0.0 到 1.0）。"""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a and not words_b:
        return 1.0
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / max(len(words_a), len(words_b))


# ---------------------------------------------------------------------------
# inspect()
# ---------------------------------------------------------------------------


def inspect(data: bytes) -> "InspectResult":
    """在不加载模型的情况下检查 THOUGHTRELAY 二进制负载。

    从原始 THOUGHTRELAY 线格式字节中解码头部和元数据。适用于
    调试线格式负载、日志记录和可观测性工具。

    参数:
        data: 原始 THOUGHTRELAY 二进制字节（来自 ``THOUGHTRELAYContext.to_bytes()`` 或传输层）。

    返回:
        包含已解码头部/元数据字段的 InspectResult。

    异常:
        DecodeError: 如果数据不是有效的 THOUGHTRELAY 二进制格式。
    """
    from .codec import decode as thoughtrelay_decode
    from .results import InspectResult

    msg = thoughtrelay_decode(data)
    h = msg.header
    m = msg.metadata

    return InspectResult(
        version=h.version,
        flags=h.flags,
        compressed=bool(h.flags & 0x01),
        has_map=bool(h.flags & 0x02),
        kv_cache=bool(h.flags & 0x04),
        payload_length=h.payload_length,
        metadata_length=h.metadata_length,
        model_id=m.model_id,
        hidden_dim=m.hidden_dim,
        num_layers=m.num_layers,
        payload_type=m.payload_type.name if hasattr(m.payload_type, "name") else str(m.payload_type),
        dtype=m.dtype.name if hasattr(m.dtype, "name") else str(m.dtype),
        tensor_shape=list(m.tensor_shape) if m.tensor_shape else [],
        mode=m.mode.name if hasattr(m.mode, "name") else str(m.mode),
        session_id=m.session_id,
        source_agent_id=m.source_agent_id,
        target_agent_id=m.target_agent_id,
        thoughtrelay_map_id=m.thoughtrelay_map_id,
        extra=dict(m.extra) if m.extra else {},
        raw_size=msg.raw_size,
    )
