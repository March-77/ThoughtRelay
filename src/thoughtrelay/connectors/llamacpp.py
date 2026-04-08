"""THOUGHTRELAY 通过 llama-cpp-python 连接 llama.cpp 的连接器。

在 GGUF 模型上启用隐式思考和跨模型 Rosetta Stone，
运行在 CPU 或消费级 GPU 上。使用 llama.cpp 的公共 C API
（``llama_get_embeddings_ith`` 用于隐藏状态提取，
``batch.embd`` 用于嵌入注入），通过 ctypes 实现 — 无需
fork 或自定义构建。

用法::

    from thoughtrelay.connectors.llamacpp import LlamaCppConnector

    connector = LlamaCppConnector.from_pretrained(
        "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    )
    context = connector.think("Analyze this problem", steps=10)
    answer = connector.generate("Solve step by step", context=context)

跨模型::

    researcher = LlamaCppConnector.from_pretrained("qwen2-7b.gguf")
    solver = LlamaCppConnector.from_pretrained("llama3-3b.gguf")
    context = researcher.think("Analyze this", steps=10)
    answer = solver.generate("Solve it", context=context, source=researcher,
                             cross_model=True)

需要: ``pip install thoughtrelay[llamacpp]``（安装 llama-cpp-python）
"""

import logging
import weakref
from typing import Any, Optional

from .base import EngineConnector

logger = logging.getLogger(__name__)

try:
    from ._llamacpp_compat import HAS_LLAMACPP
except ImportError:
    HAS_LLAMACPP = False


class LlamaCppConnector(EngineConnector):
    """THOUGHTRELAY 用于 llama.cpp GGUF 模型的连接器。

    支持同模型隐式思考（通过 ``embeddings=True`` +
    ``llama_get_embeddings_ith``）和跨模型 Rosetta Stone 投影。
    模型通过 llama-cpp-python 在 CPU 或 GPU 上运行。
    """

    can_think = True

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        verbose: bool = False,
        **kwargs: Any,
    ):
        if not HAS_LLAMACPP:
            raise ImportError(
                "LlamaCppConnector requires llama-cpp-python. "
                "Install with: pip install thoughtrelay[llamacpp]"
            )

        import llama_cpp  # noqa: F401

        self._model_path = model_path
        self._verbose = verbose
        self._n_ctx = n_ctx
        self._n_gpu_layers = n_gpu_layers
        self._init_kwargs = kwargs

        # 以 embedding=True 加载模型以启用隐藏状态提取
        # 通过 llama_get_embeddings_ith（无需 cb_eval）。
        self._model = llama_cpp.Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            embedding=True,
            **kwargs,
        )

        # 提取模型身份
        self._n_embd = self._model.n_embd()
        self._n_vocab = self._model.n_vocab()
        self._n_layer = None
        meta = self._model.metadata or {}
        for key, val in meta.items():
            if "block_count" in key:
                try:
                    self._n_layer = int(val)
                except (ValueError, TypeError):
                    pass
                break

        logger.info(
            "LlamaCppConnector loaded: %s (n_embd=%d, n_vocab=%d, n_layer=%s)",
            model_path, self._n_embd, self._n_vocab, self._n_layer,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        verbose: bool = False,
        **kwargs: Any,
    ) -> "LlamaCppConnector":
        """加载 GGUF 模型用于隐式通信。

        参数:
            model_path: GGUF 模型文件路径。
            n_ctx: 上下文窗口大小（默认: 4096）。
            n_gpu_layers: 卸载到 GPU 的层数（-1 = 全部）。
            verbose: 启用 llama.cpp 日志。

        返回:
            LlamaCppConnector 实例。
        """
        return cls(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            **kwargs,
        )

    def think(
        self,
        prompt: str,
        steps: int = 10,
        **kwargs: Any,
    ) -> Any:
        """运行 N 步隐式思考并返回 THOUGHTRELAYContext。

        创建一个带有 ``embeddings=True`` 的上下文（无需 cb_eval）。
        隐藏状态在每次解码后通过 ``llama_get_embeddings_ith(-1)``
        提取。上下文保持活跃，以便 generate() 可以直接
        在丰富的 KV-cache 上解码求解器 prompt。

        参数:
            prompt: 输入 prompt。
            steps: 隐式思考步数（默认: 10）。

        返回:
            包含丰富隐藏状态和活跃上下文的 THOUGHTRELAYContext。
        """
        import ctypes

        import numpy as np
        from llama_cpp import llama_cpp as lc

        from ..context import THOUGHTRELAYContext
        from ..realign import normalize_to_target, project_to_embedding_space

        model_ptr = self._model._model.model
        n_embd = self._n_embd

        # 创建带有 embeddings=True 的上下文 — 通过 llama_get_embeddings_ith
        # 获取隐藏状态，无需 cb_eval（cb_eval 会破坏上下文并中断生成）。
        ctx_params = lc.llama_context_default_params()
        ctx_params.n_ctx = self._n_ctx
        ctx_params.n_batch = self._n_ctx  # 必须在一次解码中容纳完整 prompt
        ctx_params.embeddings = True

        think_ctx = lc.llama_new_context_with_model(model_ptr, ctx_params)
        if not think_ctx:
            logger.warning("think(): Failed to create context")
            return None

        # 应用聊天模板并分词。没有模板时，
        # 指令模型不知道何时开始/停止生成。
        tokens = self._apply_chat_template(prompt)
        n_tokens = len(tokens)

        # 步骤 0：对 prompt token 的初始前向传播
        batch = lc.llama_batch_init(n_tokens, 0, 1)
        try:
            for i, tok in enumerate(tokens):
                batch.token[i] = tok
                batch.pos[i] = i
                batch.seq_id[i][0] = 0
                batch.n_seq_id[i] = 1
                batch.logits[i] = 1 if i == n_tokens - 1 else 0
            batch.n_tokens = n_tokens

            rc = lc.llama_decode(think_ctx, batch)
            if rc != 0:
                logger.warning("think(): initial decode failed (rc=%d)", rc)
                lc.llama_free(think_ctx)
                return None
        finally:
            lc.llama_batch_free(batch)

        # 通过嵌入 API 提取隐藏状态（无需 cb_eval）
        hidden = self._get_embeddings(lc, think_ctx, n_embd)
        if hidden is None:
            logger.warning("think(): llama_get_embeddings_ith returned NULL")
            lc.llama_free(think_ctx)
            return None

        # 从 GGUF 加载嵌入权重用于投影（缓存，numpy）
        embed_weight, target_norm = self._get_embed_weight()
        if target_norm is None:
            target_norm = float(np.linalg.norm(hidden, axis=-1).mean())

        n_past = n_tokens
        steps_completed = 0

        # 步骤 1..N：隐式思考循环
        for step in range(steps):
            # 将隐藏状态投影回嵌入空间
            if embed_weight is not None:
                projected = project_to_embedding_space(
                    hidden, embed_weight, temperature=1.0,
                )
                projected = normalize_to_target(projected, target_norm)
            else:
                projected = normalize_to_target(hidden, target_norm)
            proj_np = np.ascontiguousarray(
                projected.squeeze(axis=0), dtype=np.float32,
            )

            # 通过 batch.embd 注入
            emb_batch = lc.llama_batch_init(1, n_embd, 1)
            try:
                ctypes.memmove(
                    emb_batch.embd,
                    proj_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.sizeof(ctypes.c_float) * n_embd,
                )
                emb_batch.n_tokens = 1
                emb_batch.pos[0] = n_past
                emb_batch.seq_id[0][0] = 0
                emb_batch.n_seq_id[0] = 1
                emb_batch.logits[0] = 1 if step == steps - 1 else 0

                rc = lc.llama_decode(think_ctx, emb_batch)
                if rc != 0:
                    logger.warning("think(): step %d decode failed (rc=%d)", step, rc)
                    break
            finally:
                lc.llama_batch_free(emb_batch)

            n_past += 1
            steps_completed += 1

            # 提取新的隐藏状态
            new_hidden = self._get_embeddings(lc, think_ctx, n_embd)
            if new_hidden is not None:
                hidden = new_hidden

        hidden = np.ascontiguousarray(
            normalize_to_target(hidden, target_norm), dtype=np.float32,
        )

        context = THOUGHTRELAYContext(
            past_key_values=None,
            model_hash="",
            num_steps=steps_completed,
            seq_len=n_past,
            hidden_dim=n_embd,
            num_layers=self._n_layer or 0,
            last_hidden_state=hidden,
        )
        context._llamacpp_ctx = think_ctx
        context._llamacpp_n_past = n_past

        # 注册析构器，确保即使 generate() 从未被调用，
        # C 上下文也能被释放。在自行释放上下文的 generate()
        # 路径中会分离析构器以避免双重释放。
        context._llamacpp_finalizer = weakref.finalize(
            context, LlamaCppConnector._free_ctx, think_ctx,
        )

        logger.info(
            "think(): %d/%d latent steps, n_past=%d, hidden norm=%.3f",
            steps_completed, steps, n_past, float(np.linalg.norm(hidden)),
        )

        return context

    def _apply_chat_template(self, prompt: str) -> list:
        """应用模型自有的聊天模板并分词。

        从 GGUF 元数据中读取 Jinja2 聊天模板并用 prompt 渲染。
        这是模型无关的 — 任何在其 GGUF 文件中有
        ``tokenizer.chat_template`` 的模型都可以自动工作
        （ChatML、Llama 3、Mistral、Gemma、Phi 等）。

        如果找不到模板或渲染失败，则回退到 ChatML。
        """
        template_str = self._get_chat_template()

        if template_str:
            try:
                # 空系统消息抑制模型特定的默认值
                #（例如 "You are Qwen..."），这些默认值会给 KV-cache
                # 添加噪声并损害隐式思考质量。
                messages = [
                    {"role": "system", "content": ""},
                    {"role": "user", "content": prompt},
                ]
                formatted = self._render_chat_template(
                    template_str, messages,
                )
                if formatted:
                    return self._tokenize_with_special(formatted)
            except Exception as e:
                logger.debug("Chat template rendering failed: %s", e)

        # 最后的回退方案：ChatML（最常见的指令格式）
        formatted = (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return self._tokenize_with_special(formatted)

    def _get_chat_template(self) -> Optional[str]:
        """从 GGUF 元数据中读取 Jinja2 聊天模板。

        如果未找到模板则返回 None。
        """
        if hasattr(self, "_cached_chat_template"):
            return self._cached_chat_template

        meta = self._model.metadata or {}
        template = None
        for key, val in meta.items():
            if "chat_template" in key:
                template = val
                break

        self._cached_chat_template = template
        return template

    @staticmethod
    def _render_chat_template(
        template_str: str,
        messages: list,
        add_generation_prompt: bool = True,
    ) -> Optional[str]:
        """用消息渲染 Jinja2 聊天模板。

        使用与 HuggingFace tokenizers 和 llama-cpp-python 相同的
        渲染方式。Jinja2 是 torch 和 transformers 的传递依赖，
        因此始终可用。

        参数:
            template_str: 来自 GGUF 元数据的 Jinja2 模板。
            messages: ``{"role": ..., "content": ...}`` 字典列表。
            add_generation_prompt: 追加助手轮开始标记。

        返回:
            渲染后的 prompt 字符串，失败时返回 None。
        """
        try:
            from jinja2 import BaseLoader, Environment

            env = Environment(
                loader=BaseLoader(),
                keep_trailing_newline=True,
            )
            # 某些模板调用 raise_exception 进行验证
            env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(
                ValueError(msg),
            )
            tmpl = env.from_string(template_str)
            return tmpl.render(
                messages=messages,
                add_generation_prompt=add_generation_prompt,
                bos_token="",  # BOS 由 tokenize(add_bos=True) 处理
                eos_token="",
            )
        except ImportError:
            logger.debug("jinja2 not available for template rendering")
            return None

    def _tokenize_with_special(self, text: str) -> list:
        """分词文本，识别如 <|im_start|> 等特殊 token。

        先尝试 ``special=True``（较新的 llama-cpp-python），
        对于旧版本回退到不使用该参数。
        """
        try:
            return self._model.tokenize(
                text.encode("utf-8"), add_bos=True, special=True,
            )
        except TypeError:
            return self._model.tokenize(
                text.encode("utf-8"), add_bos=True,
            )

    @staticmethod
    def _get_embeddings(lc: Any, ctx: Any, n_embd: int) -> Any:
        """通过 llama_get_embeddings_ith 从上下文中提取隐藏状态。

        返回形状为 [1, n_embd]（float32）的 numpy 数组。
        """
        import ctypes

        import numpy as np

        emb_ptr = lc.llama_get_embeddings_ith(ctx, -1)
        if not emb_ptr:
            return None
        arr = (ctypes.c_float * n_embd).from_address(
            ctypes.addressof(emb_ptr.contents),
        )
        data = np.array(arr, dtype=np.float32, copy=True)
        return data.reshape(1, n_embd)  # [1, n_embd]

    def generate(
        self,
        prompt: str,
        context: Optional[Any] = None,
        source: Optional["LlamaCppConnector"] = None,
        cross_model: bool = False,
        max_tokens: int = 512,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        **kwargs: Any,
    ) -> str:
        """生成文本，可选地使用隐式上下文。

        当 ``context`` 具有活跃的 llama_context（来自 think()）时，
        求解器 prompt 直接解码到丰富的 KV-cache 上。
        模型关注所有 prompt token + 所有 N 个隐式步骤位置，
        匹配 HuggingFace 连接器的行为。

        对于跨模型或反序列化的上下文（无活跃上下文），
        回退到通过 batch.embd 的单嵌入注入。

        参数:
            prompt: 输入 prompt。
            context: 先前 think() 调用产生的 THOUGHTRELAYContext。
            source: 跨模型 Rosetta Stone 的源连接器。
            cross_model: 启用跨模型投影。
            max_tokens: 最大生成 token 数。
            max_new_tokens: max_tokens 的别名（ABC 兼容性）。
            temperature: 采样温度。
            top_p: 核采样阈值。

        返回:
            生成的文本字符串。
        """
        # ABC 兼容性：max_new_tokens 优先
        if max_new_tokens is not None:
            max_tokens = max_new_tokens

        # 如果没有上下文，正常生成
        if context is None:
            output = self._model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            return output["choices"][0]["text"]

        # 检查活跃的 think 上下文（同模型，来自 think()）
        think_ctx = getattr(context, "_llamacpp_ctx", None)
        if think_ctx is not None and not cross_model:
            return self._generate_on_think_ctx(
                prompt, context, max_tokens, temperature, top_p,
            )

        # 回退：跨模型或无活跃上下文 — 使用嵌入注入。
        # 如果存在 C 上下文则释放（此路径不使用它）。
        self._release_ctx(context)

        hidden = getattr(context, "last_hidden_state", None)
        if hidden is None:
            output = self._model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            return output["choices"][0]["text"]

        if cross_model and source is not None:
            hidden = self._project_rosetta(hidden, source)

        return self._generate_with_embedding(
            prompt, hidden, max_tokens, temperature, top_p,
        )

    def _generate_on_think_ctx(
        self,
        prompt: str,
        context: Any,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        """在活跃的 think 上下文的丰富 KV-cache 上生成。

        将求解器 prompt token 直接解码到 think 上下文
        （其中包含所有 prompt + 隐式步骤 KV 条目），
        然后运行自回归生成。模型关注完整的丰富上下文。
        完成后释放 think 上下文。
        """
        from llama_cpp import llama_cpp as lc

        think_ctx = context._llamacpp_ctx
        n_past = context._llamacpp_n_past

        try:
            # 如果求解器 prompt 与 think prompt 不同，
            # 将其解码到 think 上下文，以便模型能同时关注两者。
            # 如果 prompt 相同（或为空），跳过 — KV-cache
            # 已包含我们需要的一切。
            n_cur = n_past

            if prompt:
                tokens = self._apply_chat_template(prompt)
                if tokens:
                    batch = lc.llama_batch_init(len(tokens), 0, 1)
                    try:
                        for i, tok in enumerate(tokens):
                            batch.token[i] = tok
                            batch.pos[i] = n_past + i
                            batch.seq_id[i][0] = 0
                            batch.n_seq_id[i] = 1
                            batch.logits[i] = 1 if i == len(tokens) - 1 else 0
                        batch.n_tokens = len(tokens)

                        rc = lc.llama_decode(think_ctx, batch)
                        if rc != 0:
                            logger.warning("generate(): prompt decode failed (rc=%d)", rc)
                            return ""
                    finally:
                        lc.llama_batch_free(batch)
                    n_cur = n_past + len(tokens)

            # 使用 token ID 和文本双重停止检测的自回归生成。
            # Token ID 捕获 EOS/<|im_end|>（当模型以特殊 token 形式发出时）。
            # 文本检测捕获常见情况：量化/小模型产生多轮幻觉
            # 延续（例如，没有 ChatML 标记的裸 "Human:"）。
            sampler = self._make_sampler(lc, temperature, top_p)
            next_batch = lc.llama_batch_init(1, 0, 1)
            stop_tokens = self._get_stop_tokens()
            stop_strings = self._get_stop_strings()
            generated_text = ""
            stopped = False

            try:
                for _ in range(max_tokens):
                    token_id = lc.llama_sampler_sample(sampler, think_ctx, -1)
                    lc.llama_sampler_accept(sampler, token_id)

                    if token_id in stop_tokens:
                        stopped = True
                        break

                    # 增量解码用于基于文本的停止检查
                    try:
                        piece = self._model.detokenize(
                            [token_id], special=True,
                        ).decode("utf-8", errors="replace")
                    except TypeError:
                        piece = self._model.detokenize(
                            [token_id],
                        ).decode("utf-8", errors="replace")
                    generated_text += piece

                    # 检查最近文本中的停止字符串
                    if stop_strings:
                        tail = generated_text[-64:]
                        for ss in stop_strings:
                            if ss in tail:
                                # 在停止字符串处截断
                                idx = generated_text.rfind(ss)
                                if idx >= 0:
                                    generated_text = generated_text[:idx]
                                stopped = True
                                break
                    if stopped:
                        break

                    next_batch.token[0] = token_id
                    next_batch.pos[0] = n_cur
                    next_batch.seq_id[0][0] = 0
                    next_batch.n_seq_id[0] = 1
                    next_batch.logits[0] = 1
                    next_batch.n_tokens = 1
                    n_cur += 1

                    rc = lc.llama_decode(think_ctx, next_batch)
                    if rc != 0:
                        break
            finally:
                lc.llama_sampler_free(sampler)
                lc.llama_batch_free(next_batch)

            logger.debug(
                "generate(): think_ctx with %d enriched positions + "
                "%d prompt tokens, generated %d chars, stopped=%s",
                n_past, n_cur - n_past, len(generated_text), stopped,
            )
            return generated_text

        finally:
            # 在手动释放前分离析构器以避免双重释放
            finalizer = getattr(context, "_llamacpp_finalizer", None)
            if finalizer:
                finalizer.detach()
            lc.llama_free(think_ctx)
            context._llamacpp_ctx = None

    def _generate_with_embedding(
        self,
        prompt: str,
        embedding: Any,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        """通过 batch.embd 使用前置嵌入生成文本。

        创建一个专用上下文（不与模型的内部上下文共享），
        以便并发调用不会破坏状态。

        流程:
        1. 通过 batch.embd 在位置 0 注入嵌入
        2. 在位置 1..L 解码 prompt token
        3. 从位置 L+1 开始自回归生成
        """
        import ctypes
        import numpy as np
        from llama_cpp import llama_cpp

        model_ptr = self._model._model.model
        n_embd = self._n_embd

        # 确保嵌入为 float32 numpy [n_embd]
        if hasattr(embedding, "numpy"):
            emb_np = embedding.detach().cpu().float().numpy()
        else:
            emb_np = np.asarray(embedding, dtype=np.float32)
        emb_np = emb_np.reshape(-1).astype(np.float32)
        if emb_np.shape[0] != n_embd:
            logger.warning(
                "Embedding dim %d != model n_embd %d, skipping injection",
                emb_np.shape[0], n_embd,
            )
            output = self._model(
                prompt, max_tokens=max_tokens, temperature=temperature,
            )
            return output["choices"][0]["text"]

        # 创建专用上下文以避免破坏模型的内部上下文。
        # 在下面的 finally 块中释放。
        ctx_params = llama_cpp.llama_context_default_params()
        ctx_params.n_ctx = self._n_ctx
        ctx_params.n_batch = self._n_ctx
        ctx = llama_cpp.llama_new_context_with_model(model_ptr, ctx_params)
        if not ctx:
            logger.warning("_generate_with_embedding: failed to create context")
            output = self._model(
                prompt, max_tokens=max_tokens, temperature=temperature,
            )
            return output["choices"][0]["text"]

        try:
            # 步骤 1：通过 batch.embd 在位置 0 注入嵌入
            emb_batch = llama_cpp.llama_batch_init(1, n_embd, 1)
            try:
                ctypes.memmove(
                    emb_batch.embd,
                    emb_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.sizeof(ctypes.c_float) * n_embd,
                )
                emb_batch.n_tokens = 1
                emb_batch.pos[0] = 0
                emb_batch.seq_id[0][0] = 0
                emb_batch.n_seq_id[0] = 1
                emb_batch.logits[0] = 0  # 前缀不需要 logits

                rc = llama_cpp.llama_decode(ctx, emb_batch)
                if rc != 0:
                    logger.warning(
                        "Embedding decode failed (rc=%d), falling back to text", rc,
                    )
                    output = self._model(
                        prompt, max_tokens=max_tokens, temperature=temperature,
                    )
                    return output["choices"][0]["text"]
            finally:
                llama_cpp.llama_batch_free(emb_batch)

            # 步骤 2：在位置 1..L 解码 prompt token
            tokens = self._apply_chat_template(prompt)
            n_prompt = len(tokens)

            tok_batch = llama_cpp.llama_batch_init(n_prompt, 0, 1)
            try:
                for i, tok in enumerate(tokens):
                    tok_batch.token[i] = tok
                    tok_batch.pos[i] = i + 1  # 为嵌入前缀偏移 1
                    tok_batch.seq_id[i][0] = 0
                    tok_batch.n_seq_id[i] = 1
                    tok_batch.logits[i] = 1 if i == n_prompt - 1 else 0
                tok_batch.n_tokens = n_prompt

                rc = llama_cpp.llama_decode(ctx, tok_batch)
                if rc != 0:
                    logger.warning("Prompt decode failed (rc=%d)", rc)
                    return ""
            finally:
                llama_cpp.llama_batch_free(tok_batch)

            # 步骤 3：使用基于文本的停止检测进行自回归生成
            sampler = self._make_sampler(llama_cpp, temperature, top_p)
            n_cur = 1 + n_prompt  # 当前位置（1 embd + L prompt）
            stop_tokens = self._get_stop_tokens()
            stop_strings = self._get_stop_strings()
            generated_text = ""
            stopped = False

            next_batch = llama_cpp.llama_batch_init(1, 0, 1)
            try:
                for _ in range(max_tokens):
                    token_id = llama_cpp.llama_sampler_sample(sampler, ctx, -1)
                    llama_cpp.llama_sampler_accept(sampler, token_id)

                    if token_id in stop_tokens:
                        stopped = True
                        break

                    try:
                        piece = self._model.detokenize(
                            [token_id], special=True,
                        ).decode("utf-8", errors="replace")
                    except TypeError:
                        piece = self._model.detokenize(
                            [token_id],
                        ).decode("utf-8", errors="replace")
                    generated_text += piece

                    if stop_strings:
                        tail = generated_text[-64:]
                        for ss in stop_strings:
                            if ss in tail:
                                idx = generated_text.rfind(ss)
                                if idx >= 0:
                                    generated_text = generated_text[:idx]
                                stopped = True
                                break
                    if stopped:
                        break

                    next_batch.token[0] = token_id
                    next_batch.pos[0] = n_cur
                    next_batch.seq_id[0][0] = 0
                    next_batch.n_seq_id[0] = 1
                    next_batch.logits[0] = 1
                    next_batch.n_tokens = 1
                    n_cur += 1

                    rc = llama_cpp.llama_decode(ctx, next_batch)
                    if rc != 0:
                        break
            finally:
                llama_cpp.llama_sampler_free(sampler)
                llama_cpp.llama_batch_free(next_batch)

            logger.debug(
                "generate(): injected embedding + %d prompt tokens, "
                "generated %d chars, stopped=%s",
                n_prompt, len(generated_text), stopped,
            )
            return generated_text

        finally:
            llama_cpp.llama_free(ctx)

    def _get_stop_tokens(self) -> set:
        """获取应停止生成的 token ID 集合。

        包括 EOS 和聊天模板结束标记（ChatML 的 <|im_end|>、
        Llama 的 </s>、Llama 3 的 <|eot_id|>）。没有这些标记，
        模型会在答案之后继续生成虚假的多轮对话。

        仅使用安全的 Python 级 API（无直接 ctypes C 调用），
        以避免跨 llama-cpp-python 版本的段错误：
        1. 从 GGUF 元数据查找 eot_token_id
        2. 在较新的 llama-cpp-python 上使用 tokenize(..., special=True)
        3. 对词表尾部进行 detokenize 扫描

        首次调用后结果会被缓存。
        """
        if hasattr(self, "_cached_stop_tokens"):
            return self._cached_stop_tokens

        stops = set()

        # 始终包含 EOS
        eos = self._model.token_eos()
        if eos >= 0:
            stops.add(eos)

        # 策略 1：从 GGUF 元数据读取 eot_token_id（最安全）
        meta = self._model.metadata or {}
        for key, val in meta.items():
            if "eot_token_id" in key:
                try:
                    eot = int(val)
                    if 0 <= eot < self._n_vocab:
                        stops.add(eot)
                        logger.debug("Found EOT from metadata %s: %d", key, eot)
                except (ValueError, TypeError):
                    pass

        # 策略 2：从聊天模板派生停止标记，然后分词
        # 这是模型无关的 — 适用于任何有模板的模型。
        stop_markers = self._get_stop_strings()  # 从模板派生
        for marker in stop_markers:
            # 仅尝试分词特殊 token 形状的标记
            if not (marker.startswith("<|") or marker.startswith("[/")):
                continue
            try:
                ids = self._model.tokenize(
                    marker.encode("utf-8"), add_bos=False, special=True,
                )
                if ids and len(ids) == 1:
                    stops.add(ids[0])
                    logger.debug(
                        "Found stop token via tokenize: %s = %d", marker, ids[0],
                    )
            except (TypeError, AttributeError):
                pass

        # 策略 3：对词表尾部进行 detokenize 扫描
        # 仅在策略 1-2 除 EOS 外未找到任何结果时使用。
        # 使用模板派生的标记作为搜索目标。
        if len(stops) <= 1:
            search_strings = {
                m for m in stop_markers
                if m.startswith("<|") or m.startswith("[/") or m == "</s>"
            }
            if search_strings:
                start = max(0, self._n_vocab - 1000)
                for token_id in range(start, self._n_vocab):
                    try:
                        piece = self._model.detokenize(
                            [token_id], special=True,
                        )
                    except TypeError:
                        piece = self._model.detokenize([token_id])
                    try:
                        text = piece.decode("utf-8", errors="replace")
                        if text in search_strings:
                            stops.add(token_id)
                            logger.debug(
                                "Found stop token via detokenize: %s = %d",
                                text, token_id,
                            )
                            if len(stops) > 3:
                                break
                    except Exception:
                        continue

        logger.info("Stop tokens: %s", stops)
        self._cached_stop_tokens = stops
        return stops

    def _get_stop_strings(self) -> list:
        """获取基于文本的生成停止字符串。

        通过渲染示例对话从模型的聊天模板派生停止字符串，
        并提取轮次之间/之后出现的标记。如果没有可用模板，
        回退到通用模式。

        这是模型无关的 — 具有自定义模板的新模型系列会自动工作。
        """
        if hasattr(self, "_cached_stop_strings"):
            return self._cached_stop_strings

        stops = []
        template_str = self._get_chat_template()

        if template_str:
            stops = self._extract_stop_strings_from_template(template_str)

        if not stops:
            # 没有模板或提取失败时的通用回退
            stops = ["<|im_end|>", "</s>"]

        # 通用停止字符串：无法从聊天模板派生的常见模型行为。
        #  由许多模型（Qwen、GPT 系列）作为实际停止信号发出，
        # 即使聊天模板使用不同的标记。
        for universal in [""]:
            if universal not in stops:
                stops.append(universal)

        # 始终添加多轮幻觉防护
        stops.extend(["\nHuman:", "\nUser:"])

        logger.info("Stop strings: %s", stops)
        self._cached_stop_strings = stops
        return stops

    @staticmethod
    def _extract_stop_strings_from_template(template_str: str) -> list:
        """从聊天模板中提取轮次结束标记。

        渲染一个包含哨兵内容的示例两轮对话，
        然后提取助手回复与下一个用户轮次之间的文本。
        这些标记是模型应发出以表示生成结束的信号。

        返回停止字符串列表，失败时返回空列表。
        """
        try:
            sentinel = "SENTINEL_RESPONSE_TEXT"
            # 渲染: user → assistant(sentinel) → user
            # sentinel 与第二个用户消息之间的文本
            # 包含轮次结束标记。
            messages = [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": sentinel},
                {"role": "user", "content": "World"},
            ]
            full = LlamaCppConnector._render_chat_template(
                template_str, messages, add_generation_prompt=False,
            )
            if not full or sentinel not in full:
                return []

            # 同时渲染仅 user + generation prompt 以找到
            # 助手开始标记（用于检测新轮次）
            gen_prompt = LlamaCppConnector._render_chat_template(
                template_str,
                [{"role": "user", "content": "Hello"}],
                add_generation_prompt=True,
            )

            # 提取：sentinel 之后到 "World" 之前的所有内容
            after_sentinel = full.split(sentinel, 1)[1]
            before_next_user = after_sentinel.split("World", 1)[0]
            # 包含轮次结束标记 + 下一轮前缀

            stops = []
            # 提取单个特殊 token 模式 (<|...|>, [/INST] 等)
            import re
            special_tokens = re.findall(
                r"<\|[^|]+\|>|\[/?[A-Z]+\]|</s>", before_next_user,
            )
            for tok in special_tokens:
                if tok not in stops:
                    stops.append(tok)

            # 如果能找到，也添加下一轮开始的标记
            if gen_prompt:
                after_hello = gen_prompt.split("Hello", 1)
                if len(after_hello) > 1:
                    turn_markers = re.findall(
                        r"<\|[^|]+\|>|\[/?[A-Z]+\]|</s>",
                        after_hello[1],
                    )
                    # 生成前最后一个特殊 token 是助手开始标记 —
                    # 如果在生成过程中看到它则停止
                    for tok in turn_markers:
                        if tok not in stops:
                            stops.append(tok)

            return stops
        except Exception:
            return []

    def _get_embed_weight(self) -> tuple:
        """获取缓存的嵌入权重矩阵和目标范数作为 numpy 数组。

        首次调用时从 GGUF 文件提取并反量化 token_embd.weight，
        然后返回缓存版本。

        返回:
            (embed_weight_np, target_norm_float) 或失败时 (None, None)。
        """
        if hasattr(self, "_embed_weight_cache"):
            return self._embed_weight_cache

        try:
            import numpy as np
            from ._llamacpp_compat import extract_gguf_embedding_weights
            emb_np = extract_gguf_embedding_weights(self._model_path)
            target_norm = float(np.linalg.norm(emb_np, axis=1).mean())
            self._embed_weight_cache = (emb_np, target_norm)
            return self._embed_weight_cache
        except Exception as e:
            logger.warning("Cannot load embed weights for projection: %s", e)
            self._embed_weight_cache = (None, None)
            return (None, None)

    @staticmethod
    def _free_ctx(ctx: Any) -> None:
        """释放 llama_context。用作 weakref.finalize 回调。"""
        if ctx is not None:
            try:
                from llama_cpp import llama_cpp as lc
                lc.llama_free(ctx)
            except Exception:
                pass

    @staticmethod
    def _release_ctx(context: Any) -> None:
        """从 THOUGHTRELAYContext 分离析构器并释放 C 上下文。"""
        think_ctx = getattr(context, "_llamacpp_ctx", None)
        if think_ctx is None:
            return
        finalizer = getattr(context, "_llamacpp_finalizer", None)
        if finalizer:
            finalizer.detach()
        try:
            from llama_cpp import llama_cpp as lc
            lc.llama_free(think_ctx)
        except Exception:
            pass
        context._llamacpp_ctx = None

    @staticmethod
    def _make_sampler(lc: Any, temperature: float, top_p: float) -> Any:
        """创建匹配 llama-cpp-python 行为的采样器链。

        当 temperature=0 时，仅使用贪心采样（无 top_k/top_p/dist）。
        这匹配 llama-cpp-python 的 _init_sampler 在 temp=0 时切换到
        贪心模式。使用 temp(0)+dist(0) 会因 softmax 中的
        -inf logit 处理而产生垃圾结果。
        """
        sampler_params = lc.llama_sampler_chain_default_params()
        sampler = lc.llama_sampler_chain_init(sampler_params)

        if temperature == 0.0:
            greedy_s = lc.llama_sampler_init_greedy()
            lc.llama_sampler_chain_add(sampler, greedy_s)
        else:
            top_k_s = lc.llama_sampler_init_top_k(40)
            lc.llama_sampler_chain_add(sampler, top_k_s)

            top_p_s = lc.llama_sampler_init_top_p(top_p, 1)
            lc.llama_sampler_chain_add(sampler, top_p_s)

            temp_s = lc.llama_sampler_init_temp(temperature)
            lc.llama_sampler_chain_add(sampler, temp_s)

            dist_s = lc.llama_sampler_init_dist(0)
            lc.llama_sampler_chain_add(sampler, dist_s)

        return sampler

    def _project_rosetta(self, hidden: Any, source: "LlamaCppConnector") -> Any:
        """将隐藏状态从源模型空间投影到目标模型空间。

        从两个 GGUF 文件中提取嵌入权重并使用词表中介投影
        （与 HuggingFace 连接器相同的算法）。
        需要 ``gguf`` 包进行反量化。

        返回 numpy 数组。
        """
        import numpy as np
        from ..rosetta.project import vocabulary_mediated_projection

        # 使用两个连接器的缓存嵌入权重（numpy 数组）
        tgt_weight, target_norm = self._get_embed_weight()
        src_weight, _ = source._get_embed_weight()

        if tgt_weight is None:
            logger.warning("Cannot load target embed weights for rosetta")
            return hidden
        if src_weight is None:
            logger.warning("Cannot load source embed weights for rosetta")
            return hidden

        projected = vocabulary_mediated_projection(
            hidden,
            src_weight,
            tgt_weight,
            temperature=1.0,
            target_norm=target_norm,
        )

        logger.info(
            "Rosetta projection: [%d] -> [%d], norm=%.3f",
            hidden.shape[-1], projected.shape[-1],
            float(np.linalg.norm(projected)),
        )
        return projected

    # --- EngineConnector ABC 实现 ---

    def get_model_identity(self):
        from ..types import ModelIdentity
        return ModelIdentity(
            model_id=self._model_path,
            hidden_dim=self._n_embd,
            num_layers=self._n_layer or 0,
        )

    def extract_hidden_state(self, input_ids, attention_mask=None, past_key_values=None):
        raise NotImplementedError(
            "Use think() for hidden state extraction on llama.cpp"
        )

    def inject_and_generate(self, inputs_embeds, attention_mask=None,
                            past_key_values=None, max_new_tokens=512,
                            temperature=0.7, top_p=0.95):
        raise NotImplementedError(
            "Use generate(prompt, context=) for embedding injection on llama.cpp"
        )

    def get_embedding_weights(self):
        # GGUF 模型以量化格式存储权重 — 提取
        # 全精度嵌入权重需要反量化
        return (None, None)

    def tokenize(self, text):
        if not HAS_LLAMACPP:
            raise ImportError("llama-cpp-python required")
        return self._model.tokenize(text.encode("utf-8"), add_bos=True)

    def needs_realignment(self) -> bool:
        # GGUF 模型通常具有绑定权重
        return False
