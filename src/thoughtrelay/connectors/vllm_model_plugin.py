"""THOUGHTRELAY 用于 vLLM 的隐式思考模型插件。

封装 vLLM 模型类，在预填充期间添加 N 个隐式前向传播步骤。
每一步提取最后一个隐藏状态，将其投影回嵌入空间，
并将其作为下一个输入输入——在 KV-cache 中构建推理状态
而不生成文本 token。

隐式循环使用 extend 模式：prompt 用 N 个占位符 token
填充（通过 ``prepare_latent_prompt``）。每一步写入一个
新位置（L, L+1, ..., L+N-1），创建一个因果链，其中
每一步关注所有先前的隐式位置。这匹配 HuggingFace
参考实现的 ``generate_latent_steps()``。

步骤之间，创建一个新的 ForwardContext，设置解码式的注意力元数据
（max_query_len=1），遵循 vLLM EAGLE 推测解码提议器
使用的相同模式。

通过 ``vllm.general_plugins`` 入口点注册，以便被所有
vLLM 进程自动发现（包括通过多进程生成的 worker）。

FRAGILE(vllm): F8 -- Qwen2ForCausalLM 导入路径, F9 -- ModelRegistry API。
在 vLLM 0.17-0.18 上验证。
"""

import logging
import os
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_DEFAULT_LATENT_STEPS = 20

# 加载的目标模型权重缓存：model_id → (embed_weight, tokenizer, config)
_target_weights_cache: Dict[str, Tuple[Any, Any, Any]] = {}


def register():
    """vLLM 插件系统调用的入口点。

    为支持的架构注册 THOUGHTRELAY 隐式模型包装器：
    Qwen2、Llama、Mistral、Gemma。用户通过
    ``hf_overrides={"architectures": ["THOUGHTRELAYLatent<Arch>ForCausalLM"]}``
    激活。

    使用字符串形式的注册（"module:ClassName"）进行延迟加载，
    以避免 vLLM worker 进程中的 CUDA 重新初始化问题。
    """
    from ._vllm_compat import HAS_VLLM_MODELS, ModelRegistry

    if not HAS_VLLM_MODELS:
        logger.warning("vLLM ModelRegistry not available -- THOUGHTRELAY model plugin not registered")
        return

    _module = "thoughtrelay.connectors.vllm_model_plugin"
    _models = {
        "THOUGHTRELAYLatentQwen2ForCausalLM": "Qwen2ForCausalLM",
        "THOUGHTRELAYLatentLlamaForCausalLM": "LlamaForCausalLM",
        "THOUGHTRELAYLatentMistralForCausalLM": "MistralForCausalLM",
        "THOUGHTRELAYLatentGemmaForCausalLM": "GemmaForCausalLM",
    }

    registered = []
    for thoughtrelay_name, orig_name in _models.items():
        ModelRegistry.register_model(thoughtrelay_name, f"{_module}:{thoughtrelay_name}")
        registered.append(thoughtrelay_name)

        # 可选：覆盖内置类以自动激活
        env_key = f"THOUGHTRELAY_OVERRIDE_{orig_name.replace('ForCausalLM', '').upper()}"
        if os.environ.get(env_key, "0") == "1":
            ModelRegistry.register_model(orig_name, f"{_module}:{thoughtrelay_name}")
            registered.append(f"{orig_name}(override)")

    logger.info(
        "THOUGHTRELAY latent model plugin registered: %s (latent_steps=%s)",
        ", ".join(registered),
        os.environ.get("THOUGHTRELAY_LATENT_STEPS", str(_DEFAULT_LATENT_STEPS)),
    )


# ---------------------------------------------------------------------------
# 目标模型权重加载（用于跨模型 Rosetta Stone）
# ---------------------------------------------------------------------------

def _load_target_model_weights(model_id: str) -> Tuple[Any, Any, Any]:
    """加载目标模型的 embed_tokens 权重、tokenizer 和配置。

    使用 safetensors 以最小化内存（仅加载嵌入张量）。
    结果缓存在 ``_target_weights_cache`` 中供复用。

    返回:
        (embed_weight, tokenizer, config) 元组。
    """
    if model_id in _target_weights_cache:
        return _target_weights_cache[model_id]

    import json

    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    embed_weight = None
    try:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open

        # 尝试单个 safetensors 文件
        try:
            path = hf_hub_download(model_id, "model.safetensors")
            with safe_open(path, framework="pt") as f:
                embed_weight = f.get_tensor("model.embed_tokens.weight")
        except Exception:
            # 尝试分片模型
            index_path = hf_hub_download(model_id, "model.safetensors.index.json")
            with open(index_path) as f:
                index = json.load(f)
            shard = index["weight_map"].get("model.embed_tokens.weight")
            if shard:
                shard_path = hf_hub_download(model_id, shard)
                with safe_open(shard_path, framework="pt") as f:
                    embed_weight = f.get_tensor("model.embed_tokens.weight")
    except ImportError:
        logger.warning("safetensors/huggingface_hub not available for weight loading")

    if embed_weight is None:
        raise RuntimeError(
            f"Could not load embed_tokens.weight from {model_id}. "
            "Ensure safetensors and huggingface_hub are installed."
        )

    result = (embed_weight, tokenizer, config)
    _target_weights_cache[model_id] = result
    logger.info(
        "Loaded target model weights: %s, embed shape=%s",
        model_id, list(embed_weight.shape),
    )
    return result


# ---------------------------------------------------------------------------
# 共享投影逻辑（由真实类和桩类共同使用）
# ---------------------------------------------------------------------------

def _setup_projection_from_weights(embed_weight, lm_head_weight, is_tied):
    """从模型权重计算投影状态。

    返回 (is_tied, embed_weight_np, w_realign_np, target_norm_float)。
    权重以 numpy float32 数组形式返回（缓存在 CPU），
    以便隐式循环不在每次迭代时从 GPU 复制。
    """
    import numpy as np
    import torch

    if is_tied:
        embed_np = embed_weight.detach().cpu().float().numpy()
        target_norm = float(np.linalg.norm(embed_np, axis=1).mean())
        return True, np.ascontiguousarray(embed_np), None, target_norm
    else:
        in_w = embed_weight.detach().to(device="cpu", dtype=torch.float32)
        out_w = lm_head_weight.detach().to(device="cpu", dtype=torch.float32)

        min_vocab = min(in_w.shape[0], out_w.shape[0])
        in_w = in_w[:min_vocab]
        out_w = out_w[:min_vocab]

        gram = torch.matmul(out_w.T, out_w)
        reg = 1e-5 * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        gram = gram + reg
        rhs = torch.matmul(out_w.T, in_w)
        w_realign = torch.linalg.solve(gram, rhs)

        target_norm = float(in_w.norm(dim=1).mean().item())
        return (
            False,
            None,
            np.ascontiguousarray(w_realign.numpy()),
            target_norm,
        )


def _project_hidden_state(hidden_state, is_tied, embed_weight, w_realign, target_norm):
    """将隐藏状态投影回嵌入空间。

    对齐函数返回 numpy 数组 — 转换回 torch 用于 vLLM
    模型前向传播。
    """
    import numpy as np
    import torch

    from ..realign import apply_realignment, normalize_to_target, project_to_embedding_space

    if is_tied:
        projected = project_to_embedding_space(hidden_state, embed_weight, temperature=1.0)
        if target_norm is not None:
            projected = normalize_to_target(projected, target_norm)
    else:
        projected = apply_realignment(hidden_state, w_realign, target_norm)

    # 将 numpy 转换回 torch 用于 vLLM 模型前向传播
    if isinstance(projected, np.ndarray):
        device = hidden_state.device if hasattr(hidden_state, "device") else "cpu"
        dtype = hidden_state.dtype if hasattr(hidden_state, "dtype") and isinstance(hidden_state.dtype, torch.dtype) else torch.float32
        projected = torch.from_numpy(projected).to(device=device, dtype=dtype)

    return projected


# ---------------------------------------------------------------------------
# 真实 vLLM 模型类的工厂
# ---------------------------------------------------------------------------

def _make_latent_model_cls(base_cls: type) -> type:
    """为任何 vLLM 模型类创建隐式思考包装器的工厂。

    返回的类在定义时继承自 ``base_cls``，
    避免运行时 ``__bases__`` 变更。
    """

    class _THOUGHTRELAYLatentModel(base_cls):

        def __init__(self, *, vllm_config=None, prefix: str = "", **kwargs):
            self._num_latent_steps = int(
                os.environ.get("THOUGHTRELAY_LATENT_STEPS", str(_DEFAULT_LATENT_STEPS))
            )

            base_cls.__init__(self, vllm_config=vllm_config, prefix=prefix, **kwargs)

            self._vllm_config = vllm_config
            self._check_parallelism(vllm_config)

            self._block_size = 16
            if vllm_config is not None:
                cache_config = getattr(vllm_config, "cache_config", None)
                if cache_config is not None:
                    self._block_size = getattr(cache_config, "block_size", 16)

            self._projection_ready = False
            self._is_tied = True
            self._embed_weight = None
            self._w_realign = None
            self._target_norm = None

            # 跨模型 Rosetta Stone 投影状态（延迟读取 — KV
            # 连接器在其 __init__ 期间设置 THOUGHTRELAY_TARGET_MODEL，
            # 这在 vLLM 的初始化序列中模型加载之后运行）。
            self._cross_model_ready = False
            self._thoughtrelay_map = None
            self._source_lm_head_cpu = None

            logger.info(
                "THOUGHTRELAYLatentModel(%s) initialized with %d latent steps, block_size=%d",
                base_cls.__name__, self._num_latent_steps, self._block_size,
            )

        def _check_parallelism(self, vllm_config: Any) -> None:
            """在张量/流水线并行下禁用隐式步骤。"""
            if vllm_config is None:
                return
            parallel_config = getattr(vllm_config, "parallel_config", None)
            if parallel_config is None:
                return
            tp = getattr(parallel_config, "tensor_parallel_size", 1)
            pp = getattr(parallel_config, "pipeline_parallel_size", 1)
            if tp > 1:
                logger.warning("TP=%d detected -- latent steps disabled.", tp)
                self._num_latent_steps = 0
            if pp > 1:
                logger.warning("PP=%d detected -- latent steps disabled.", pp)
                self._num_latent_steps = 0

        def _setup_projection(self):
            """检测绑定/未绑定权重并缓存投影状态。"""
            from ..realign import needs_realignment

            config = self.config if hasattr(self, "config") else None
            if config is None:
                self._is_tied = True
                self._projection_ready = True
                return

            is_tied = not needs_realignment(config)
            embed = self._get_embed_weight()
            lm_head = self._get_lm_head_weight()

            if embed is None or (not is_tied and lm_head is None):
                logger.warning("Cannot access model weights -- latent steps disabled")
                self._num_latent_steps = 0
                self._projection_ready = True
                return

            try:
                self._is_tied, self._embed_weight, self._w_realign, self._target_norm = (
                    _setup_projection_from_weights(embed, lm_head, is_tied)
                )
            except Exception as e:
                logger.warning("Projection setup failed: %s -- latent steps disabled", e)
                self._num_latent_steps = 0

            self._projection_ready = True

        def _get_embed_weight(self) -> Optional[Any]:
            model = getattr(self, "model", None)
            if model is not None:
                embed = getattr(model, "embed_tokens", None)
                if embed is not None and hasattr(embed, "weight"):
                    return embed.weight
            if hasattr(self, "get_input_embeddings"):
                embed = self.get_input_embeddings()
                if embed is not None and hasattr(embed, "weight"):
                    return embed.weight
            return None

        def _get_lm_head_weight(self) -> Optional[Any]:
            lm_head = getattr(self, "lm_head", None)
            if lm_head is not None and hasattr(lm_head, "weight"):
                return lm_head.weight
            return None

        def _setup_cross_model(self) -> None:
            """加载目标模型权重并构建 THOUGHTRELAYMap 用于 Rosetta Stone 投影。

            当设置了 ``thoughtrelay_target_model`` 时，在首次预填充时
            延迟调用。仅加载目标模型的 embed_tokens 权重（约 600MB）
            和 tokenizer — 而非完整模型。
            """
            self._cross_model_ready = True
            target_model_id = os.environ.get("THOUGHTRELAY_TARGET_MODEL", "")
            if not target_model_id:
                return

            try:
                target_embed, target_tokenizer, target_config = (
                    _load_target_model_weights(target_model_id)
                )

                import torch

                # 源 lm_head 权重（CPU float32）用于投影
                lm_head = self._get_lm_head_weight()
                if lm_head is None:
                    lm_head = self._get_embed_weight()  # 绑定权重
                if lm_head is None:
                    logger.warning("No lm_head weight for cross-model projection")
                    return
                self._source_lm_head_cpu = lm_head.detach().cpu().to(torch.float32)

                # 源模型身份：优先使用显式的 THOUGHTRELAY_SOURCE_MODEL
                # （通过 kv_connector_extra_config 中的 thoughtrelay_source_model 设置），
                # 回退到 config._name_or_path。
                source_model_id = os.environ.get(
                    "THOUGHTRELAY_SOURCE_MODEL",
                    getattr(self.config, "_name_or_path", "unknown"),
                )
                source_config_dict = (
                    self.config.to_dict() if hasattr(self.config, "to_dict") else {}
                )
                target_config_dict = (
                    target_config.to_dict() if hasattr(target_config, "to_dict") else {}
                )

                # 加载源 tokenizer。_name_or_path 可能是本地
                # 目录，在此机器上不存在。
                from transformers import AutoTokenizer
                try:
                    source_tokenizer = AutoTokenizer.from_pretrained(source_model_id)
                except (OSError, ValueError):
                    logger.warning(
                        "Cannot load tokenizer for '%s' (may be a local path). "
                        "Cross-model projection disabled.",
                        source_model_id,
                    )
                    return

                # 通过 calibrate_from_weights 构建 THOUGHTRELAYMap
                from ..rosetta.calibrate import calibrate_from_weights
                self._thoughtrelay_map = calibrate_from_weights(
                    source_model_id=source_model_id,
                    source_config_dict=source_config_dict,
                    target_model_id=target_model_id,
                    target_config_dict=target_config_dict,
                    target_embed_weight=target_embed,
                    source_tokenizer=source_tokenizer,
                    target_tokenizer=target_tokenizer,
                    auto_save=True,
                )
                logger.info(
                    "Cross-model projection ready: %s -> %s (%s)",
                    source_model_id, target_model_id, self._thoughtrelay_map.method.value,
                )
            except Exception as e:
                logger.warning("Cross-model setup failed: %s", e, exc_info=True)
                self._thoughtrelay_map = None

        def _project_cross_model(
            self, last_hiddens: Any, input_ids: Any,
            query_start_loc: Any, prefill_req_indices: list,
            num_prefill: int,
        ) -> None:
            """通过 Rosetta Stone 投影丰富的隐藏状态用于跨模型传输。

            在隐式循环之后运行。对于每个预填充请求，将
            丰富的隐藏状态投影到目标模型的嵌入空间，并
            存储在模块级 ``_PROJECTED_EMBEDDINGS`` 字典中，
            供 KV 连接器刷新到磁盘。
            """
            if not self._cross_model_ready:
                self._setup_cross_model()
            if self._thoughtrelay_map is None:
                return

            import torch
            from ..rosetta.project import (
                vocabulary_mediated_projection,
                vocab_overlap_projection,
            )
            from ..types import ProjectionMethod
            from .vllm_kv_connector import (
                _PROJECTED_EMBEDDINGS,
                _REQUEST_STORE_KEYS,
                compute_request_hash,
            )

            # 尝试从前向上下文获取 request_id 用于 _REQUEST_STORE_KEYS
            # 查找。连接器的 build_connector_meta 解析显式的
            # 存储 key（来自 kv_transfer_params）并存储映射。
            _fwd_req_id = ""
            try:
                from vllm.forward_context import get_forward_context as _gfc
                _ctx = _gfc()
                _fwd_req_id = str(getattr(_ctx, "request_id", ""))
                if not _fwd_req_id and hasattr(_ctx, "requests") and _ctx.requests:
                    _fwd_req_id = str(getattr(_ctx.requests[0], "request_id", ""))
            except Exception:
                pass

            for i in range(num_prefill):
              try:
                req_idx = prefill_req_indices[i]
                chunk_start = int(query_start_loc[req_idx].item())
                chunk_end = int(query_start_loc[req_idx + 1].item())

                # CPU 端投影（约 1ms）
                hidden_cpu = last_hiddens[i : i + 1].detach().cpu().to(torch.float32)

                if self._thoughtrelay_map.method == ProjectionMethod.VOCAB_OVERLAP:
                    projected = vocab_overlap_projection(
                        hidden_cpu,
                        self._source_lm_head_cpu,
                        self._thoughtrelay_map.w_map,
                        self._thoughtrelay_map.src_indices,
                        target_norm=self._thoughtrelay_map.target_norm,
                    )
                else:
                    projected = vocabulary_mediated_projection(
                        hidden_cpu,
                        self._source_lm_head_cpu,
                        self._thoughtrelay_map.w_map,
                        target_norm=self._thoughtrelay_map.target_norm,
                    )

                # 推导 store key：使用 _REQUEST_STORE_KEYS（解析来自
                # kv_transfer_params 的显式 key），回退到块哈希。
                store_key = _REQUEST_STORE_KEYS.get(_fwd_req_id, "")
                if not store_key:
                    req_token_ids = input_ids[chunk_start:chunk_end].tolist()
                    store_key = compute_request_hash(req_token_ids)
                _PROJECTED_EMBEDDINGS[store_key] = projected.squeeze(0)

                logger.debug(
                    "Projected hidden state for cross-model: key=%s, shape=%s",
                    store_key, list(projected.shape),
                )
              except Exception as e:
                logger.warning(
                    "Cross-model projection failed for request %d: %s", i, e,
                )

        def _is_profiling(self) -> bool:
            """检测 vLLM 的性能分析阶段（attn_metadata 为 None）。"""
            try:
                from vllm.forward_context import get_forward_context
                ctx = get_forward_context()
                if getattr(ctx, "attn_metadata", None) is None:
                    return True
            except (ImportError, AssertionError, AttributeError):
                pass
            return False

        def _is_prefill(self) -> bool:
            """使用注意力元数据中的 max_query_len 检测预填充。"""
            try:
                from vllm.forward_context import get_forward_context
                ctx = get_forward_context()
                attn_metadata = getattr(ctx, "attn_metadata", None)
                if attn_metadata is None:
                    return False
                if isinstance(attn_metadata, dict) and attn_metadata:
                    any_meta = next(iter(attn_metadata.values()))
                    return getattr(any_meta, "max_query_len", 1) > 1
                return getattr(attn_metadata, "max_query_len", 1) > 1
            except (ImportError, AssertionError, AttributeError, StopIteration):
                return False

        def _should_think(self) -> bool:
            if self._num_latent_steps <= 0:
                return False
            if self._is_profiling():
                return False
            return self._is_prefill()

        def _build_latent_attn_metadata(
            self, original_meta: Any, slot_mapping: Any,
            seq_lens: Any, block_table: Any,
        ) -> Any:
            """为批量隐式步骤构建解码式的 FlashAttentionMetadata。

            每个请求获得 1 个查询 token（解码式）。
            支持批次中任意数量的请求。
            """
            import torch

            try:
                from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
            except ImportError:
                return None

            num_reqs = seq_lens.shape[0]
            device = seq_lens.device

            query_start_loc = torch.arange(
                num_reqs + 1, dtype=torch.int32, device=device,
            )

            return FlashAttentionMetadata(
                num_actual_tokens=num_reqs,
                max_query_len=1,
                query_start_loc=query_start_loc,
                max_seq_len=int(seq_lens.max().item()),
                seq_lens=seq_lens.clone(),
                block_table=block_table.clone(),
                slot_mapping=slot_mapping,
                use_cascade=False,
                common_prefix_len=0,
                cu_prefix_query_lens=None,
                prefix_kv_lens=None,
                suffix_kv_lens=None,
            )

        def _compute_slot(self, position: int, block_table: Any, req_idx: int = 0) -> int:
            """计算某位置的物理 KV-cache slot。"""
            block_idx = position // self._block_size
            block_number = block_table[req_idx, block_idx].item()
            return block_number * self._block_size + (position % self._block_size)

        def forward(
            self,
            input_ids: Any,
            positions: Any,
            intermediate_tensors: Optional[Any] = None,
            inputs_embeds: Optional[Any] = None,
            **kwargs,
        ) -> Any:
            """带有隐式思考步骤的前向传播（extend 模式）。

            prompt 必须用 N 个占位符 token 填充
            （通过 ``prepare_latent_prompt``）。
            调度器分配 L+N 个块。在隐式循环中，
            位置 L..L+N-1 获得新的 KV 条目
            （覆盖占位符 KV）。每一步看到所有先前的
            隐式位置（匹配 HuggingFace extend 的因果链）。

            位置 L..L+N-1 的占位符 KV 在每层被读取之前
            被覆盖（reshape_and_cache_flash 在注意力读取之前
            写入 K,V）。结合递增的 seq_lens，
            占位符的选择无关紧要。

            种子隐藏状态从位置 L-1（真实的最后一个 prompt token）
            提取，而非 L+N-1（最后一个占位符）。

            输出形状保持不变：[num_tokens, hidden_dim]。
            """
            import torch

            hidden_states = base_cls.forward(
                self,
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

            if not self._should_think():
                return hidden_states

            # 延迟投影设置
            if not self._projection_ready:
                self._setup_projection()

            N = self._num_latent_steps
            if N <= 0:
                return hidden_states

            # 获取前向上下文的元数据
            try:
                from vllm.forward_context import get_forward_context, set_forward_context
                fwd_ctx = get_forward_context()
                attn_metadata = fwd_ctx.attn_metadata
                if not isinstance(attn_metadata, dict) or not attn_metadata:
                    return hidden_states
            except Exception:
                return hidden_states

            first_layer_name = next(iter(attn_metadata))
            original_meta = attn_metadata[first_layer_name]

            query_start_loc = original_meta.query_start_loc
            seq_lens = original_meta.seq_lens
            block_table = original_meta.block_table
            num_reqs = seq_lens.shape[0]

            # 查找预填充请求及其真实 prompt 长度（L = seq_len - N）
            prefill_req_indices = []
            real_last_indices = []  # 扁平批次中的位置 L-1（种子）
            logit_indices = []      # 扁平批次中的位置 L+N-1（输出）
            real_prompt_lens = []   # 每个请求的 L

            for i in range(num_reqs):
                total_len = int(seq_lens[i].item())
                if total_len <= N:
                    continue
                chunk_start = int(query_start_loc[i].item())
                chunk_end = int(query_start_loc[i + 1].item())
                query_len = chunk_end - chunk_start
                if query_len <= 1:
                    continue

                # 这是一个填充的预填充请求：total_len = L + N
                L = total_len - N

                # 验证填充：最后 N 个 token 应该是位置 L-1 处
                # token 的副本（由 prepare_latent_prompt 设置）。
                # 没有正确的填充，隐式循环会覆盖真实的
                # prompt KV 条目，破坏生成。
                if input_ids is not None and query_len == total_len:
                    pad_region = input_ids[chunk_start + L : chunk_end]
                    if pad_region.numel() == N:
                        seed_tok = input_ids[chunk_start + L - 1].item()
                        if not (pad_region == seed_tok).all():
                            logger.warning(
                                "Prompt does not appear padded by prepare_latent_prompt "
                                "(last %d tokens are not copies of token at position %d). "
                                "Skipping latent steps for this request to avoid corruption.",
                                N, L - 1,
                            )
                            continue

                # 使用分块预填充时，可能只有 prompt 的一部分
                # 在此块中。我们需要完整 prompt 的最后 N 个位置
                # 在此块中才能使 extend 工作。
                # 块覆盖位置 (total_len - query_len)..total_len-1。
                chunk_first_pos = total_len - query_len
                if chunk_first_pos > L - 1:
                    # 位置 L-1（种子）不在此块中 — 跳过
                    continue

                # 块相对索引
                seed_chunk_idx = chunk_start + (L - 1 - chunk_first_pos)
                logit_chunk_idx = chunk_end - 1  # 块中最后一个 token = L+N-1

                prefill_req_indices.append(i)
                real_last_indices.append(seed_chunk_idx)
                logit_indices.append(logit_chunk_idx)
                real_prompt_lens.append(L)

            if not prefill_req_indices:
                return hidden_states

            num_prefill = len(prefill_req_indices)
            device = positions.device

            # 从位置 L-1（真实最后一个 prompt token）提取种子，而非 L+N-1
            last_hiddens = hidden_states[real_last_indices, :]

            prefill_block_table = block_table[prefill_req_indices]

            # Extend 循环：每一步写入一个新位置
            original_hidden = hidden_states
            t0 = time.monotonic()
            steps_completed = 0

            _debug = os.environ.get("THOUGHTRELAY_DEBUG", "") == "1"

            for step in range(N):
                if _debug and torch.isnan(last_hiddens).any():
                    logger.warning("NaN at latent step %d/%d -- stopping", step + 1, N)
                    break

                projected = _project_hidden_state(
                    last_hiddens, self._is_tied,
                    self._embed_weight, self._w_realign, self._target_norm,
                )
                projected = projected.to(dtype=hidden_states.dtype)

                # 此步骤的位置：L + step（每个请求不同）
                step_positions = torch.tensor(
                    [L + step for L in real_prompt_lens],
                    dtype=positions.dtype, device=device,
                )

                # 此位置的 slot
                step_slots = torch.tensor(
                    [self._compute_slot(L + step, prefill_block_table, req_idx=i)
                     for i, L in enumerate(real_prompt_lens)],
                    dtype=torch.int64, device=device,
                )

                # seq_lens 每步增长：L + step + 1
                # （关注 prompt + 所有先前的隐式步骤 + 此步骤）
                step_seq_lens = torch.tensor(
                    [L + step + 1 for L in real_prompt_lens],
                    dtype=seq_lens.dtype, device=device,
                )

                latent_meta = self._build_latent_attn_metadata(
                    original_meta, step_slots, step_seq_lens, prefill_block_table,
                )
                if latent_meta is None:
                    break

                per_layer_meta = {name: latent_meta for name in attn_metadata}
                per_layer_slots = {name: step_slots for name in attn_metadata}

                # 在 inputs_embeds 旁边传递一个虚拟的 input_ids。
                # 当 CUDA 图 / torch.compile 激活时，编译的
                # 前向传播追踪 input_ids.size()，在 None 上会失败。
                # 模型在提供 inputs_embeds 时使用它，所以
                # 虚拟 ID 被忽略。
                dummy_ids = torch.zeros(
                    num_prefill, dtype=torch.long, device=device,
                )

                with set_forward_context(
                    per_layer_meta, self._vllm_config,
                    num_tokens=num_prefill, slot_mapping=per_layer_slots,
                ):
                    step_hidden = base_cls.forward(
                        self,
                        input_ids=dummy_ids,
                        positions=step_positions,
                        intermediate_tensors=intermediate_tensors,
                        inputs_embeds=projected,
                        **kwargs,
                    )

                last_hiddens = step_hidden[:num_prefill, :] if step_hidden.dim() == 2 else step_hidden
                steps_completed = step + 1

            if steps_completed > 0:
                elapsed_ms = (time.monotonic() - t0) * 1000
                logger.debug(
                    "Latent thinking (extend): %d reqs, %d steps in %.1fms (%.1fms/step)",
                    num_prefill, steps_completed, elapsed_ms,
                    elapsed_ms / steps_completed,
                )

                # 跨模型 Rosetta Stone 投影（如果配置了）。
                # 延迟读取环境变量 — KV 连接器在模型初始化后设置。
                thoughtrelay_target = os.environ.get("THOUGHTRELAY_TARGET_MODEL", "")
                if thoughtrelay_target:
                    self._project_cross_model(
                        last_hiddens, input_ids, query_start_loc,
                        prefill_req_indices, num_prefill,
                    )

                # 用丰富的隐藏替换 logit 位置 (L+N-1)
                original_hidden = original_hidden.clone()
                for i, idx in enumerate(logit_indices):
                    original_hidden[idx, :] = last_hiddens[i, :]

            return original_hidden

    _THOUGHTRELAYLatentModel.__name__ = f"THOUGHTRELAYLatent{base_cls.__name__}"
    _THOUGHTRELAYLatentModel.__qualname__ = f"THOUGHTRELAYLatent{base_cls.__name__}"
    return _THOUGHTRELAYLatentModel


# ---------------------------------------------------------------------------
# 具体模型类
# ---------------------------------------------------------------------------

def _build_qwen2_class():
    from ._vllm_compat import HAS_QWEN2, Qwen2ForCausalLM
    if HAS_QWEN2 and Qwen2ForCausalLM is not None:
        return _make_latent_model_cls(Qwen2ForCausalLM)
    return None


def _build_llama_class():
    from ._vllm_compat import HAS_LLAMA, LlamaForCausalLM
    if HAS_LLAMA and LlamaForCausalLM is not None:
        return _make_latent_model_cls(LlamaForCausalLM)
    return None


def _build_mistral_class():
    from ._vllm_compat import HAS_MISTRAL, MistralForCausalLM
    if HAS_MISTRAL and MistralForCausalLM is not None:
        return _make_latent_model_cls(MistralForCausalLM)
    return None


def _build_gemma_class():
    from ._vllm_compat import HAS_GEMMA, GemmaForCausalLM
    if HAS_GEMMA and GemmaForCausalLM is not None:
        return _make_latent_model_cls(GemmaForCausalLM)
    return None


class _THOUGHTRELAYLatentStub:
    """用于无 vLLM 测试的桩类。"""

    _PREFILL_THRESHOLD = 2

    def __init__(self, *, vllm_config=None, prefix: str = "", **kwargs):
        self._num_latent_steps = int(
            os.environ.get("THOUGHTRELAY_LATENT_STEPS", str(_DEFAULT_LATENT_STEPS))
        )
        self.config = kwargs.get("config", None)
        self.model = kwargs.get("model", None)
        self.lm_head = kwargs.get("lm_head", None)

        self._projection_ready = False
        self._is_tied = True
        self._embed_weight = None
        self._w_realign = None
        self._target_norm = None

        # 跨模型 Rosetta Stone 投影状态
        self._thoughtrelay_target_model = os.environ.get("THOUGHTRELAY_TARGET_MODEL", "")
        self._cross_model_ready = False
        self._thoughtrelay_map = None
        self._source_lm_head_cpu = None

    def _setup_projection(self):
        from ..realign import needs_realignment

        config = self.config
        if config is None:
            self._is_tied = True
            self._projection_ready = True
            return

        is_tied = not needs_realignment(config)
        embed = self._get_embed_weight()
        lm_head = self._get_lm_head_weight()

        if embed is None or (not is_tied and lm_head is None):
            self._num_latent_steps = 0
            self._projection_ready = True
            return

        try:
            self._is_tied, self._embed_weight, self._w_realign, self._target_norm = (
                _setup_projection_from_weights(embed, lm_head, is_tied)
            )
        except Exception:
            self._num_latent_steps = 0

        self._projection_ready = True

    def _get_embed_weight(self):
        model = getattr(self, "model", None)
        if model is not None:
            embed = getattr(model, "embed_tokens", None)
            if embed is not None and hasattr(embed, "weight"):
                return embed.weight
        return None

    def _get_lm_head_weight(self):
        lm_head = getattr(self, "lm_head", None)
        if lm_head is not None and hasattr(lm_head, "weight"):
            return lm_head.weight
        return None

    def _project_hidden(self, hidden_state: Any) -> Any:
        """测试的便捷包装器。"""
        return _project_hidden_state(
            hidden_state, self._is_tied,
            self._embed_weight, self._w_realign, self._target_norm,
        )

    def _project_cross_model_stub(self, hidden_state: Any) -> Optional[Any]:
        """通过 Rosetta Stone 投影隐藏状态（测试用桩版本）。

        与真实的 ``_project_cross_model``（使用 vLLM
        元数据）不同，这直接接受单个隐藏状态张量。
        如果跨模型未设置，返回投影嵌入或 None。
        """
        if self._thoughtrelay_map is None or self._source_lm_head_cpu is None:
            return None

        import torch
        from ..rosetta.project import (
            vocabulary_mediated_projection,
            vocab_overlap_projection,
        )
        from ..types import ProjectionMethod

        hidden_cpu = hidden_state.detach().cpu().to(torch.float32)
        if hidden_cpu.dim() == 1:
            hidden_cpu = hidden_cpu.unsqueeze(0)

        if self._thoughtrelay_map.method == ProjectionMethod.VOCAB_OVERLAP:
            return vocab_overlap_projection(
                hidden_cpu,
                self._source_lm_head_cpu,
                self._thoughtrelay_map.w_map,
                self._thoughtrelay_map.src_indices,
                target_norm=self._thoughtrelay_map.target_norm,
            )
        else:
            return vocabulary_mediated_projection(
                hidden_cpu,
                self._source_lm_head_cpu,
                self._thoughtrelay_map.w_map,
                target_norm=self._thoughtrelay_map.target_norm,
            )

    def _should_think(self, seq_len: int) -> bool:
        if self._num_latent_steps <= 0:
            return False
        return seq_len > self._PREFILL_THRESHOLD

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None, **kwargs):
        import torch

        if not hasattr(self, "_mock_forward"):
            raise RuntimeError("No backend available and no _mock_forward set")

        hidden_states = self._mock_forward(
            input_ids=input_ids, positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds, **kwargs,
        )

        seq_len = 1
        if input_ids is not None and hasattr(input_ids, "shape"):
            seq_len = input_ids.shape[-1]
        elif inputs_embeds is not None and hasattr(inputs_embeds, "shape"):
            seq_len = inputs_embeds.shape[-2]

        if not self._should_think(seq_len):
            return hidden_states

        if not self._projection_ready:
            self._setup_projection()
        if self._num_latent_steps <= 0:
            return hidden_states

        original_hidden = hidden_states
        last_pos = positions[-1:] if positions is not None else None
        last_hidden = (
            hidden_states[-1:, :] if hidden_states.dim() == 2
            else hidden_states[:, -1, :]
        )

        steps_completed = 0
        for step in range(self._num_latent_steps):
            if torch.isnan(last_hidden).any():
                break

            projected = _project_hidden_state(
                last_hidden, self._is_tied,
                self._embed_weight, self._w_realign, self._target_norm,
            )
            if projected.dim() == 1:
                projected = projected.unsqueeze(0)

            step_hidden = self._mock_forward(
                input_ids=None, positions=last_pos,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=projected, **kwargs,
            )

            last_hidden = (
                step_hidden[:, -1, :] if step_hidden.dim() == 3
                else step_hidden[-1:, :]
            )
            steps_completed = step + 1

        if steps_completed > 0:
            original_hidden = original_hidden.clone()
            if original_hidden.dim() == 3:
                original_hidden[:, -1, :] = last_hidden
            else:
                original_hidden[-1:, :] = last_hidden

        return original_hidden


def _build_or_stub(builder):
    try:
        cls = builder()
        if cls is not None:
            return cls
    except Exception:
        pass
    return _THOUGHTRELAYLatentStub


THOUGHTRELAYLatentQwen2ForCausalLM = _build_or_stub(_build_qwen2_class)
THOUGHTRELAYLatentLlamaForCausalLM = _build_or_stub(_build_llama_class)
THOUGHTRELAYLatentMistralForCausalLM = _build_or_stub(_build_mistral_class)
THOUGHTRELAYLatentGemmaForCausalLM = _build_or_stub(_build_gemma_class)
