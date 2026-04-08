"""THOUGHTRELAY 用于 vLLM 的 KV-cache 连接器插件。

实现 KVConnectorBase_V1 用于多智能体 KV-cache 传输。
智能体 A 的请求产生一个 KV-cache，保存到基于文件的存储中。
智能体 B 的请求将其作为前缀加载，并基于智能体 A 的计算进行生成。

该连接器使用 block_ids 和 slot_mapping 处理从 vLLM 分页注意力
缓冲区中逐请求提取 KV，遵循与 vLLM ExampleConnector 相同的模式。

FRAGILE(vllm): F1 -- block_ids[0] 单缓存组
"""

import hashlib
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Set, Tuple, runtime_checkable

from ._vllm_compat import (
    HAS_VLLM,
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

logger = logging.getLogger(__name__)

# 调度器和 worker 连接器实例之间的模块级共享状态。
# vLLM 创建单独的 SCHEDULER 和 WORKER 连接器实例。
# 在 UniProcExecutor 中它们共享一个进程；在 MultiProcExecutor 中不共享。
# 我们使用模块级字典（适用于 UniProc），并以 FileKVStore 作为
# 跨进程场景的回退。

# request_id → store_key（prompt 哈希）。调度器设置，worker 读取。
_REQUEST_STORE_KEYS: Dict[str, str] = {}

# request_id → 待加载的 THOUGHTRELAYReqMeta。调度器通过
# update_state_after_alloc 设置，worker 通过 start_load_kv 读取。
_PENDING_LOADS: Dict[str, Any] = {}

# store_key → 投影的嵌入张量（CPU）。模型插件在跨模型
# Rosetta Stone 投影后设置，连接器刷新到 FileKVStore。
_PROJECTED_EMBEDDINGS: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# KVStore 协议 + FileKVStore 实现
# ---------------------------------------------------------------------------

@runtime_checkable
class KVStore(Protocol):
    def save_layer(self, key: str, layer_idx: int, tensor: Any) -> None: ...
    def load_layer(self, key: str, layer_idx: int) -> Optional[Any]: ...
    def has_key(self, key: str) -> bool: ...
    def get_seq_len(self, key: str) -> int: ...
    def delete(self, key: str) -> None: ...


class FileKVStore:
    """使用 torch.save 进行张量 I/O 的基于文件的 KV 存储。

    条目通过两种机制清理：

    1. **显式删除** — 调用方在完成后调用 ``delete(key)``。
       KV 连接器在智能体 B 消费智能体 A 的数据后，
       在 ``request_finished`` 中调用此方法。
    2. **TTL 清理器** — 守护线程删除 ``meta.txt`` 或
       ``projected.pt`` 早于 ``ttl`` 秒的条目。
       这捕获了崩溃或遗漏清理导致的泄漏条目。每 60 秒运行一次。

    设计决策：隐式思考产生的 KV 条目假定为一次性消费后丢弃。
    如果将来需要多消费者复用，可以延长 TTL 或从
    request_finished 中移除显式删除调用。
    """

    _DEFAULT_TTL = 300  # 5 分钟
    _REAPER_INTERVAL = 60  # 秒

    def __init__(self, store_dir: str, ttl: Optional[int] = None):
        self._dir = Path(store_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._ttl = ttl if ttl is not None else self._DEFAULT_TTL

        # 启动后台清理器线程（守护线程 — 随进程退出）
        if self._ttl > 0:
            self._reaper = threading.Thread(
                target=self._reap_loop, daemon=True, name="thoughtrelay-store-reaper",
            )
            self._reaper.start()

    def _reap_loop(self) -> None:
        """删除过期条目的后台循环。"""
        import time as _time

        while True:
            _time.sleep(self._REAPER_INTERVAL)
            try:
                self._reap_expired()
            except Exception:
                pass  # 永远不要让清理器崩溃

    def _reap_expired(self) -> None:
        """基于文件 mtime 删除早于 TTL 的条目。"""
        import shutil
        import time as _time

        if not self._dir.exists():
            return
        cutoff = _time.time() - self._ttl
        for entry in self._dir.iterdir():
            if not entry.is_dir():
                continue
            # 检查 meta.txt 或 projected.pt 的 mtime（取存在的那个）
            marker = entry / "meta.txt"
            if not marker.exists():
                marker = entry / "projected.pt"
            if not marker.exists():
                continue
            try:
                if marker.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
            except (OSError, FileNotFoundError):
                pass

    def _key_dir(self, key: str) -> Path:
        safe_key = key.replace("/", "_").replace("\\", "_")
        return self._dir / safe_key

    def save_layer(self, key: str, layer_idx: int, tensor: Any) -> None:
        import torch
        key_dir = self._key_dir(key)
        key_dir.mkdir(parents=True, exist_ok=True)
        target = key_dir / f"layer_{layer_idx}.pt"
        tmp = target.with_suffix(".pt.tmp")
        torch.save(tensor.cpu(), tmp)
        os.rename(str(tmp), str(target))

    def load_layer(self, key: str, layer_idx: int) -> Optional[Any]:
        import torch
        path = self._key_dir(key) / f"layer_{layer_idx}.pt"
        if not path.exists():
            return None
        return torch.load(path, map_location="cpu", weights_only=True)

    def save_meta(self, key: str, seq_len: int, num_layers: int) -> None:
        key_dir = self._key_dir(key)
        key_dir.mkdir(parents=True, exist_ok=True)
        target = key_dir / "meta.txt"
        tmp = target.with_suffix(".txt.tmp")
        tmp.write_text(f"{seq_len}\n{num_layers}\n")
        os.rename(str(tmp), str(target))

    def has_key(self, key: str) -> bool:
        return (self._key_dir(key) / "meta.txt").exists()

    def get_seq_len(self, key: str) -> int:
        meta = self._key_dir(key) / "meta.txt"
        if not meta.exists():
            return 0
        try:
            return int(meta.read_text().strip().split("\n")[0])
        except (ValueError, IndexError):
            return 0

    def get_num_layers(self, key: str) -> int:
        meta = self._key_dir(key) / "meta.txt"
        if not meta.exists():
            return 0
        try:
            lines = meta.read_text().strip().split("\n")
            return int(lines[1]) if len(lines) > 1 else 0
        except (ValueError, IndexError):
            return 0

    def save_projected(self, key: str, tensor: Any) -> None:
        """保存用于跨模型传输的投影嵌入。"""
        import torch
        key_dir = self._key_dir(key)
        key_dir.mkdir(parents=True, exist_ok=True)
        target = key_dir / "projected.pt"
        tmp = target.with_suffix(".pt.tmp")
        # 处理来自投影函数的 numpy 数组
        if hasattr(tensor, "cpu"):
            t = tensor.cpu()
        else:
            t = torch.from_numpy(tensor) if not isinstance(tensor, torch.Tensor) else tensor
        torch.save(t, tmp)
        os.rename(str(tmp), str(target))

    def load_projected(self, key: str) -> Optional[Any]:
        """加载用于跨模型传输的投影嵌入。"""
        import torch
        path = self._key_dir(key) / "projected.pt"
        if not path.exists():
            return None
        return torch.load(path, map_location="cpu", weights_only=True)

    def has_projected(self, key: str) -> bool:
        """检查此键是否存在投影嵌入。"""
        return (self._key_dir(key) / "projected.pt").exists()

    def delete(self, key: str) -> None:
        import shutil
        key_dir = self._key_dir(key)
        if key_dir.exists():
            shutil.rmtree(key_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 元数据
# ---------------------------------------------------------------------------

@dataclass
class THOUGHTRELAYReqMeta:
    """KV 连接器操作的逐请求元数据。"""

    request_id: str
    store_key: str
    num_tokens: int = 0
    num_external_tokens: int = 0
    num_computed_tokens: int = 0
    block_ids: List[int] = field(default_factory=list)

    @classmethod
    def from_request(cls, request: Any, store_key: str = "") -> "THOUGHTRELAYReqMeta":
        req_id = str(getattr(request, "request_id", "default"))
        if not store_key:
            # 检查 kv_transfer_params 中的显式 store_key
            # （通过 SamplingParams(extra_args={"kv_transfer_params": {"store_key": "..."}}) 设置）
            kv_params = getattr(request, "kv_transfer_params", None)
            if isinstance(kv_params, dict):
                store_key = kv_params.get("store_key", "")
            if not store_key:
                prompt_ids = getattr(request, "prompt_token_ids", None)
                if prompt_ids:
                    store_key = compute_request_hash(prompt_ids)
                else:
                    store_key = req_id
        return cls(request_id=req_id, store_key=store_key)


class THOUGHTRELAYConnectorMetadata(KVConnectorMetadata):
    def __init__(self, requests: Optional[List[THOUGHTRELAYReqMeta]] = None):
        self.requests: List[THOUGHTRELAYReqMeta] = requests or []


# ---------------------------------------------------------------------------
# Slot mapping 辅助函数
# ---------------------------------------------------------------------------

def _compute_slot_mapping(block_ids: List[int], block_size: int, num_tokens: int) -> Any:
    """从 block ID 计算物理 slot 索引。

    slot = block_id * block_size + block 内偏移

    遵循 vLLM ExampleConnector 模式。
    """
    import torch

    block_ids_t = torch.tensor(block_ids, dtype=torch.long)
    offsets = torch.arange(block_size, dtype=torch.long)
    mapping = block_ids_t.reshape(-1, 1) * block_size + offsets.reshape(1, -1)
    return mapping.flatten()[:num_tokens]


def _extract_request_kv(kv_cache: Any, slot_mapping: Any) -> Any:
    """从完整分页缓冲区提取逐请求 KV 条目。

    参数:
        kv_cache: 完整分页缓冲区 [2, num_blocks, block_size, num_kv_heads, head_dim]
        slot_mapping: 物理 slot 索引 [num_tokens]

    返回:
        逐请求 KV [2, num_tokens, num_kv_heads * head_dim]
    """
    slot_mapping = slot_mapping.to(kv_cache.device)
    num_pages = kv_cache.shape[1]
    page_size = kv_cache.shape[2]
    flat = kv_cache.reshape(2, num_pages * page_size, -1)
    return flat[:, slot_mapping, :].clone()


def _inject_request_kv(kv_cache: Any, slot_mapping: Any, kv_data: Any) -> None:
    """将逐请求 KV 条目注入分页缓冲区。

    参数:
        kv_cache: 完整分页缓冲区 [2, num_blocks, block_size, num_kv_heads, head_dim]
        slot_mapping: 物理 slot 索引 [num_tokens]
        kv_data: 逐请求 KV [2, num_tokens, num_kv_heads * head_dim]
    """
    slot_mapping = slot_mapping.to(kv_cache.device)
    kv_data = kv_data.to(kv_cache.device)
    num_pages = kv_cache.shape[1]
    page_size = kv_cache.shape[2]
    flat = kv_cache.reshape(2, num_pages * page_size, -1)
    flat[:, slot_mapping, :] = kv_data


# ---------------------------------------------------------------------------
# 主连接器
# ---------------------------------------------------------------------------

class THOUGHTRELAYKVConnectorV1Dynamic(KVConnectorBase_V1):
    """THOUGHTRELAY 用于通过 vLLM 进行多智能体传输的 KV-cache 连接器。

    智能体 A 的请求：模型插件运行隐式步骤，请求完成，
    连接器从分页缓冲区提取逐请求 KV 并保存到存储。

    智能体 B 的请求：连接器检测存储中匹配的 KV，
    告知调度器外部 token，在前向传播之前将存储的 KV
    注入到分配的块中。

    需要 UniProcExecutor（单进程 vLLM）。模块级共享状态
    （``_REQUEST_STORE_KEYS``、``_PENDING_LOADS``、``_PROJECTED_EMBEDDINGS``）
    不是进程安全的，无法与 MultiProcExecutor 一起工作。

    通过 kv_connector_extra_config 配置:
        thoughtrelay_latent_steps: 隐式思考步数（默认: 20）
        thoughtrelay_store_dir: KV-cache 文件目录（默认: /tmp/thoughtrelay_kv_store）
        thoughtrelay_store_ttl: 存储条目的 TTL 秒数（默认: 300）
        thoughtrelay_target_model: 跨模型 Rosetta Stone 的目标模型（可选）
        thoughtrelay_source_model: 源模型 HF ID，从本地路径加载模型时需要
            （可选，从配置自动检测）
    """

    def __init__(self, vllm_config=None, role=None, kv_cache_config=None, **kwargs):
        self._extra_config: Dict[str, Any] = {}
        if vllm_config is not None:
            kv_config = getattr(vllm_config, "kv_transfer_config", None)
            if kv_config is not None:
                self._extra_config = getattr(kv_config, "kv_connector_extra_config", {}) or {}

        if HAS_VLLM and vllm_config is not None:
            init_kwargs = dict(vllm_config=vllm_config, role=role, **kwargs)
            if kv_cache_config is not None:
                init_kwargs["kv_cache_config"] = kv_cache_config
            super().__init__(**init_kwargs)
            self._role = role
        else:
            self._role = role

        # 通过环境变量将配置桥接到模型插件。vLLM 每个角色创建
        # 恰好一个连接器，因此进程级环境变量是安全的。
        # 注意：模型插件的 __init__ 可能先于连接器的
        # __init__ 运行（vLLM 先加载模型）。
        # 调用方应在创建引擎之前预设这些环境变量作为变通方案。
        latent_steps = self._extra_config.get("thoughtrelay_latent_steps", 20)
        os.environ["THOUGHTRELAY_LATENT_STEPS"] = str(latent_steps)

        target_model = self._extra_config.get("thoughtrelay_target_model", "")
        if target_model:
            os.environ["THOUGHTRELAY_TARGET_MODEL"] = target_model
        else:
            os.environ.pop("THOUGHTRELAY_TARGET_MODEL", None)

        # 可选：显式的源模型 ID，用于 tokenizer 加载。
        # 当源模型从本地路径加载且与 HuggingFace ID 不匹配时需要。
        source_model = self._extra_config.get("thoughtrelay_source_model", "")
        if source_model:
            os.environ["THOUGHTRELAY_SOURCE_MODEL"] = source_model
        else:
            os.environ.pop("THOUGHTRELAY_SOURCE_MODEL", None)

        # 存储
        store_dir = self._extra_config.get(
            "thoughtrelay_store_dir",
            os.environ.get("THOUGHTRELAY_KV_STORE_DIR", "/tmp/thoughtrelay_kv_store"),
        )
        store_ttl = self._extra_config.get("thoughtrelay_store_ttl", FileKVStore._DEFAULT_TTL)
        self._store = FileKVStore(store_dir, ttl=store_ttl)

        # Slot mapping 计算的块大小
        self._block_size = 16
        if vllm_config is not None:
            cache_config = getattr(vllm_config, "cache_config", None)
            if cache_config is not None:
                self._block_size = getattr(cache_config, "block_size", 16)

        # GPU KV 缓存缓冲区（通过 register_kv_caches 设置）
        self._kv_caches: Optional[Dict[str, Any]] = None

        # 待保存数据（来自 worker save_kv_layer → wait_for_save）
        self._pending_saves: Dict[str, Dict] = {}
        # 待加载元数据（来自调度器 → worker）
        self._pending_loads: Dict[str, THOUGHTRELAYReqMeta] = {}
        self._lock = threading.RLock()
        self._save_error_count = 0
        self._save_thread: Optional[threading.Thread] = None

        # 跨模型模式：跳过 KV 层保存（对不同的模型无用）。
        # 投影嵌入在 wait_for_save 中同步保存。
        self._cross_model_only = bool(target_model)

        logger.info(
            "THOUGHTRELAYKVConnectorV1Dynamic initialized: store=%s, block_size=%d, "
            "latent_steps=%s, cross_model=%s",
            store_dir, self._block_size, latent_steps,
            target_model or "(none)",
        )

    @property
    def role(self):
        if self._role is not None:
            return self._role
        return KVConnectorRole.WORKER

    def requires_piecewise_for_cudagraph(self) -> bool:
        return True

    # ----- 保存端（智能体 A 完成 → KV 提取并保存）-----

    def save_kv_layer(self, layer_name: str, kv_tensor: Any,
                      attn_metadata: Any, **kwargs) -> None:
        """在前向传播期间从分页缓冲区提取逐请求 KV。

        处理多请求批次：遍历所有预填充请求
        （query_len > 1）并独立提取每个请求的 KV。
        解码请求（query_len == 1）被跳过。
        提取的数据在内存中排队（_pending_saves），
        由 wait_for_save 异步刷新到磁盘。

        在跨模型模式下完全跳过 — 模型 A 的完整 KV cache
        对模型 B 是无用的。只有投影嵌入有意义。
        """
        if self._cross_model_only:
            return

        layer_idx = _parse_layer_index(layer_name)
        if layer_idx is None:
            return

        try:
            from vllm.forward_context import get_forward_context
            ctx = get_forward_context()
            fwd_meta = getattr(ctx, "attn_metadata", None)
            if fwd_meta is None:
                return

            if isinstance(fwd_meta, dict):
                layer_meta = fwd_meta.get(layer_name)
                if layer_meta is None:
                    return
            else:
                layer_meta = fwd_meta

            # 仅在预填充批次期间保存
            max_query_len = getattr(layer_meta, "max_query_len", 1)
            if max_query_len <= 1:
                return

            block_table = getattr(layer_meta, "block_table", None)
            seq_lens = getattr(layer_meta, "seq_lens", None)
            query_start_loc = getattr(layer_meta, "query_start_loc", None)
            if block_table is None or seq_lens is None:
                return

            num_reqs = seq_lens.shape[0]

            # 遍历所有请求，提取预填充的请求
            for req_idx in range(num_reqs):
                num_tokens = int(seq_lens[req_idx].item())
                if num_tokens <= 0:
                    continue

                # 在混合批次中跳过解码请求（query_len == 1）
                if query_start_loc is not None and req_idx + 1 < query_start_loc.shape[0]:
                    query_len = int(query_start_loc[req_idx + 1].item()) - int(
                        query_start_loc[req_idx].item()
                    )
                    if query_len <= 1:
                        continue

                # 提取此请求的 KV
                num_blocks_needed = (num_tokens + self._block_size - 1) // self._block_size
                block_ids = block_table[req_idx, :num_blocks_needed].tolist()
                slot_mapping = _compute_slot_mapping(block_ids, self._block_size, num_tokens)
                # GPU→CPU 复制（快速，7B 模型每层约 1ms）
                per_request_kv = _extract_request_kv(kv_tensor, slot_mapping)

                # 推导 store key。对于第一个请求，尝试模块级映射。
                # 对于批次中的后续请求，使用块表派生的 key（每个请求唯一）。
                if req_idx == 0:
                    request_id = self._extract_request_id(ctx)
                    store_key = _REQUEST_STORE_KEYS.get(request_id, request_id)
                else:
                    # 使用 block_ids 哈希作为此请求的唯一 key
                    store_key = compute_request_hash(block_ids)

                with self._lock:
                    if store_key not in self._pending_saves:
                        self._pending_saves[store_key] = {"num_tokens": num_tokens}
                    self._pending_saves[store_key][layer_idx] = per_request_kv

        except Exception as e:
            self._save_error_count += 1
            lvl = logging.WARNING if self._save_error_count <= 3 else logging.DEBUG
            logger.log(lvl, "save_kv_layer error (#%d): %s", self._save_error_count, e)

    def wait_for_save(self) -> None:
        """在后台线程中将所有待保存数据刷新到存储。"""
        # 等待仍在运行的先前保存线程，以避免两个
        # 线程同时写入相同的存储 key。
        prev = self._save_thread
        if prev is not None and prev.is_alive():
            prev.join(timeout=10.0)

        with self._lock:
            pending = dict(self._pending_saves)
            self._pending_saves.clear()

            # 同时排空来自模型插件的投影嵌入。
            # 在同一锁下以保持一致性，尽管在 UniProcExecutor 中
            # 模型前向和 wait_for_save 是顺序执行的。
            projected = dict(_PROJECTED_EMBEDDINGS)
            _PROJECTED_EMBEDDINGS.clear()
            if projected:
                logger.debug(
                    "wait_for_save: draining %d projected embeddings",
                    len(projected),
                )

        if not pending and not projected:
            return

        # 同步刷新投影嵌入 — 它们很小（约 6KB，<1ms），
        # 调用方在 generate() 返回后立即需要。
        for store_key, emb_tensor in projected.items():
            try:
                self._store.save_projected(store_key, emb_tensor)
                logger.debug(
                    "Saved projected embedding for %s: shape=%s",
                    store_key, list(emb_tensor.shape),
                )
            except Exception as e:
                logger.warning(
                    "Failed to save projected embedding for %s: %s",
                    store_key, e,
                )

        if not pending:
            return

        # KV 层很大（28 层 × 数 MB）— 在后台刷新
        def _flush():
            for store_key, layers_data in pending.items():
                num_tokens = layers_data.pop("num_tokens", 0)
                num_layers = 0
                try:
                    for lid, kv_data in sorted(layers_data.items()):
                        if not isinstance(lid, int):
                            continue
                        self._store.save_layer(store_key, lid, kv_data)
                        num_layers += 1
                    if num_layers > 0:
                        self._store.save_meta(store_key, num_tokens, num_layers)
                        logger.debug(
                            "Saved KV for %s: %d layers, %d tokens",
                            store_key, num_layers, num_tokens,
                        )
                except Exception as e:
                    logger.warning("Failed to flush KV for %s: %s", store_key, e)

        # 在后台线程中运行以避免阻塞模型运行器
        t = threading.Thread(target=_flush, daemon=True)
        t.start()
        # 存储线程引用以便 request_finished 在需要时等待
        self._save_thread = t

    def request_finished(
        self, request: Any, block_ids: Optional[List[int]] = None, **kwargs,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """请求完成时调用。确保待保存数据完成。

        在消费端（智能体 B），还删除已消费的存储条目。
        来自隐式思考的 KV 条目是一次性的：
        由智能体 A 产生，被智能体 B 消费，然后丢弃。
        TTL 清理器捕获被此显式清理遗漏的条目。
        """
        # 如果有待保存数据则触发刷新
        self.wait_for_save()
        # 如果有正在运行的后台保存线程则等待
        save_thread = getattr(self, "_save_thread", None)
        if save_thread is not None and save_thread.is_alive():
            save_thread.join(timeout=5.0)
        # 清理 request_id → store_key 映射
        req_id = str(getattr(request, "request_id", ""))
        store_key = ""
        if req_id:
            store_key = _REQUEST_STORE_KEYS.pop(req_id, "")
        # 删除已消费的存储条目（仅消费端）。
        # _consumed_keys 在 KV 注入时由 start_load_kv 填充。
        consumed = getattr(self, "_consumed_keys", set())
        if store_key and store_key in consumed:
            self._store.delete(store_key)
            consumed.discard(store_key)
            logger.debug("Deleted consumed store entry: %s", store_key)
        return (True, None)

    # ----- 加载端（智能体 B 开始 → 从存储注入 KV）-----

    def start_load_kv(self, forward_context: Any = None, **kwargs) -> None:
        """在前向传播之前将存储的 KV 注入分页缓冲区。

        使用待加载元数据（来自调度器的 block_ids）计算
        slot_mapping，然后将存储的 KV 写入分配的块。
        """
        if forward_context is None or self._kv_caches is None:
            return

        # 从模块级字典读取（由调度器实例设置）
        pending = dict(_PENDING_LOADS)
        if not pending:
            return

        logger.debug(
            "start_load_kv: %d pending loads, kv_caches registered",
            len(pending),
        )

        for req_id, meta in pending.items():
            try:
                if not self._store.has_key(meta.store_key):
                    continue

                slot_mapping = _compute_slot_mapping(
                    meta.block_ids, self._block_size, meta.num_external_tokens,
                )

                layers_loaded = 0
                for layer_name, kv_cache in self._kv_caches.items():
                    layer_idx = _parse_layer_index(layer_name)
                    if layer_idx is None:
                        continue

                    stored_kv = self._store.load_layer(meta.store_key, layer_idx)
                    if stored_kv is None:
                        continue

                    if layers_loaded == 0:
                        logger.debug(
                            "Injecting KV: store_key=%s, %d tokens into %d slots",
                            meta.store_key, stored_kv.shape[1],
                            slot_mapping.shape[0],
                        )

                    # 按 num_computed_tokens 偏移：当缓存前缀
                    # 激活时，位置 0..K 已在 KV cache 中。
                    # 调度器为位置 K..K+matched 分配了 slot。
                    # 我们必须注入 stored_kv[K:K+matched]，而不是 [0:matched]。
                    offset = meta.num_computed_tokens
                    num_slots = slot_mapping.shape[0]
                    end = offset + num_slots
                    if end > stored_kv.shape[1]:
                        end = stored_kv.shape[1]
                    stored_kv = stored_kv[:, offset:end, :]
                    # 如果 stored_kv 的 token 少于 slot 数则截断 slot_mapping
                    if stored_kv.shape[1] < num_slots:
                        slot_mapping = slot_mapping[:stored_kv.shape[1]]

                    _inject_request_kv(kv_cache, slot_mapping, stored_kv)
                    layers_loaded += 1

                if layers_loaded > 0:
                    logger.debug(
                        "Loaded KV for %s: %d layers, %d tokens",
                        meta.store_key, layers_loaded, meta.num_external_tokens,
                    )
                    # 在 request_finished 中跟踪已消费的 key 用于清理
                    if not hasattr(self, "_consumed_keys"):
                        self._consumed_keys: Set[str] = set()
                    self._consumed_keys.add(meta.store_key)
            except Exception as e:
                logger.warning("start_load_kv failed for %s: %s", req_id, e)

        # 从模块级字典清除已处理的加载
        for req_id in pending:
            _PENDING_LOADS.pop(req_id, None)

    def wait_for_layer_load(self, layer_name: str, **kwargs) -> Optional[Any]:
        """空操作 — 注入在 start_load_kv 中完成。"""
        return None

    # ----- 调度器方法 -----

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int, **kwargs,
    ) -> Tuple[int, bool]:
        """告诉调度器我们可以从存储提供多少 token。

        如果智能体 A 的 KV 在存储中可用于此 prompt，
        返回 token 数。调度器将分配块并将它们标记为外部的。
        """
        meta = THOUGHTRELAYReqMeta.from_request(request)
        seq_len = self._store.get_seq_len(meta.store_key)

        if seq_len <= 0:
            return (0, False)

        matched = max(0, seq_len - num_computed_tokens)

        # 限制为 prompt_len - 1，为调度器留出 1 个 token。
        # 这是同步 KV 连接器的标准模式：
        # vLLM 要求每次前向传播至少有 1 个新 token 来产生
        # 第一个解码 token 的 logits。ExampleConnector 也
        # 做同样的处理（匹配 prompt_token_ids[:-1]）。
        # 即使异步路径在 _update_waiting_for_remote_kv 中
        # 内部也应用了此调整。
        prompt_len = getattr(request, "num_tokens", None)
        if prompt_len is None:
            prompt_ids = getattr(request, "prompt_token_ids", None)
            prompt_len = len(prompt_ids) if prompt_ids else 0
        if prompt_len > 0 and matched >= prompt_len - num_computed_tokens:
            matched = max(0, prompt_len - num_computed_tokens - 1)

        # 缓存 num_computed_tokens 以便 update_state_after_alloc
        # 记录在 THOUGHTRELAYReqMeta 中。start_load_kv 需要此偏移量
        # 在缓存前缀激活时将存储的 KV 注入到正确位置。
        self._last_num_computed: Dict[str, int] = getattr(self, "_last_num_computed", {})
        self._last_num_computed[meta.request_id] = num_computed_tokens

        return (matched, False)

    def update_state_after_alloc(
        self, request: Any, blocks: Any, num_external_tokens: int,
    ) -> None:
        """记录待加载的块分配。

        调度器为外部 token 分配了块。我们保存 block_ids
        以便 start_load_kv 可以将 KV 注入到正确的 slot。
        """
        if num_external_tokens <= 0:
            return

        meta = THOUGHTRELAYReqMeta.from_request(request)

        # FRAGILE(vllm): F1 -- 单缓存组
        try:
            if hasattr(blocks, "get_block_ids"):
                block_list = list(blocks.get_block_ids()[0])
            elif hasattr(blocks, "__getitem__"):
                block_list = list(blocks[0]) if len(blocks) > 0 else []
            else:
                block_list = list(blocks) if blocks else []
        except (TypeError, IndexError):
            block_list = []

        meta.block_ids = block_list
        meta.num_external_tokens = num_external_tokens

        # 获取由 get_num_new_matched_tokens 缓存的 num_computed_tokens。
        # start_load_kv 使用此值偏移到存储的 KV，以便
        # 缓存前缀位置不被重复。
        _last = getattr(self, "_last_num_computed", {})
        meta.num_computed_tokens = _last.pop(meta.request_id, 0)

        # 使用模块级字典（在调度器和 worker 实例之间共享）
        _PENDING_LOADS[meta.request_id] = meta

        logger.debug(
            "Scheduled load for %s: %d external tokens, %d blocks",
            meta.store_key, num_external_tokens, len(block_list),
        )

    def build_connector_meta(self, scheduler_output: Any) -> "KVConnectorMetadata":
        """构建元数据以将存储 key 从调度器传递给 worker。

        调度器可以访问 prompt_token_ids（用于哈希）。
        Worker 需要 store key 用于 save_kv_layer。
        此方法桥接它们。
        """
        req_metas = []
        try:
            new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
            if new_reqs:
                for req in new_reqs:
                    meta = THOUGHTRELAYReqMeta.from_request(req)
                    # 为 worker 注册 request_id → store_key 映射
                    _REQUEST_STORE_KEYS[meta.request_id] = meta.store_key
                    # 检查我们是否有此请求的 KV（加载路径）
                    if self._store.has_key(meta.store_key):
                        meta.num_external_tokens = self._store.get_seq_len(meta.store_key)
                    req_metas.append(meta)
        except Exception as e:
            logger.debug("build_connector_meta: %s", e)

        return THOUGHTRELAYConnectorMetadata(requests=req_metas)

    # ----- 注册和统计 -----

    def register_kv_caches(self, kv_caches: Dict[str, Any]) -> None:
        """存储 vLLM GPU KV 缓存缓冲区的引用。

        用于 request_finished（提取）和 start_load_kv（注入）。
        """
        self._kv_caches = kv_caches
        logger.debug(
            "Registered %d KV cache layers: %s",
            len(kv_caches),
            list(kv_caches.keys())[:3],
        )

    def handle_preemptions(self, **kwargs) -> None:
        pass

    def get_block_ids_with_load_errors(self, **kwargs) -> Set[int]:
        return set()

    def get_kv_connector_stats(self, **kwargs) -> Any:
        return None

    # ----- 辅助方法 -----

    def _extract_request_id(self, obj: Any) -> str:
        if hasattr(obj, "request_id"):
            return str(obj.request_id)
        if hasattr(obj, "requests") and obj.requests:
            first = obj.requests[0]
            if hasattr(first, "request_id"):
                return str(first.request_id)
        if isinstance(obj, list) and obj:
            return self._extract_request_id(obj[0])
        if isinstance(obj, str):
            return obj
        return "default"

    def _derive_store_key(self, obj: Any) -> str:
        prompt_ids = getattr(obj, "prompt_token_ids", None)
        if prompt_ids:
            return compute_request_hash(prompt_ids)
        if hasattr(obj, "requests") and obj.requests:
            first = obj.requests[0]
            prompt_ids = getattr(first, "prompt_token_ids", None)
            if prompt_ids:
                return compute_request_hash(prompt_ids)
        return self._extract_request_id(obj)


# ---------------------------------------------------------------------------
# 模块级辅助函数
# ---------------------------------------------------------------------------

def _parse_layer_index(layer_name: str) -> Optional[int]:
    match = re.search(r"layers\.(\d+)", layer_name)
    if match:
        return int(match.group(1))
    return None


_MAX_LATENT_STEPS = 100


def prepare_latent_prompt(token_ids: List[int], latent_steps: int = 20) -> List[int]:
    """用最后一个 token 的 N 个副本填充 prompt，用于 extend 模式的隐式思考。

    模型插件检测到填充并在位置 L..L+N-1 运行 N 个隐式步骤，
    创建一个因果链的丰富 KV 条目。
    占位符 KV 在被读取之前被覆盖（对任何 token 都安全）。

    参数:
        token_ids: 原始 prompt token ID。
        latent_steps: 隐式思考步数（默认: 20，最大: 100）。

    返回:
        填充后的 token ID：原始 + 最后一个 token 的 N 个副本。

    异常:
        ValueError: 如果 latent_steps 超过最大值。
    """
    if latent_steps > _MAX_LATENT_STEPS:
        raise ValueError(
            f"latent_steps={latent_steps} exceeds maximum {_MAX_LATENT_STEPS}. "
            "Beyond 20 steps, accuracy degrades due to noise accumulation."
        )
    if not token_ids or latent_steps <= 0:
        return list(token_ids)
    return list(token_ids) + [token_ids[-1]] * latent_steps


def compute_request_hash(token_ids: List[int]) -> str:
    data = ",".join(str(t) for t in token_ids).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


def make_sampling_params(store_key: str, **kwargs: Any) -> Any:
    """创建带有显式 THOUGHTRELAY 存储 key 的 vLLM SamplingParams。

    存储 key 允许智能体 B 检索智能体 A 的 KV-cache 或
    投影嵌入，即使使用不同的 prompt。没有此项，
    存储 key 从 prompt token 哈希推导，要求两个智能体
    使用相同的 prompt。

    参数:
        store_key: 存储的共享 key（任意字符串）。
        **kwargs: 传递给 ``vllm.SamplingParams`` 的参数
            （例如 max_tokens、temperature）。

    返回:
        在 ``extra_args`` 中包含存储 key 的 ``vllm.SamplingParams``。

    示例::

        # 智能体 A（研究者）
        params_a = make_sampling_params("problem-42", max_tokens=1)
        engine_a.generate([researcher_prompt], params_a)

        # 智能体 B（求解器）— 不同 prompt，相同存储 key
        params_b = make_sampling_params("problem-42", max_tokens=256)
        engine_b.generate([solver_prompt], params_b)
    """
    import vllm

    extra_args = kwargs.pop("extra_args", None) or {}
    extra_args["kv_transfer_params"] = {"store_key": store_key}
    return vllm.SamplingParams(extra_args=extra_args, **kwargs)


def load_projected_embedding(store_dir: str, store_key: str) -> Optional[Any]:
    """从文件存储加载投影嵌入。

    智能体 B 的辅助函数，用于检索智能体 A 在
    其隐式思考步骤后保存的 Rosetta Stone 投影嵌入。

    参数:
        store_dir: 共享 THOUGHTRELAY 存储目录的路径。
        store_key: 存储 key（通常来自 compute_request_hash）。

    返回:
        投影嵌入张量 [D_tgt]，如果未找到则返回 None。
    """
    store = FileKVStore(store_dir)
    return store.load_projected(store_key)


def generate_with_rosetta(
    engine: Any,
    prompt_token_ids: List[int],
    store_dir: str,
    store_key: str,
    sampling_params: Any,
    model_id: Optional[str] = None,
) -> Any:
    """通过 vLLM 从 Rosetta Stone 投影嵌入生成。

    加载智能体 A 保存的投影嵌入，将其作为虚拟上下文
    token 前置到 prompt，并通过 vLLM 的 ``prompt_embeds``
    路径生成。如果未找到投影嵌入或引擎不支持
    prompt 嵌入，则回退到基于 token 的正常生成。

    参数:
        engine: 智能体 B 的 vLLM ``LLM`` 实例（无需特殊配置）。
        prompt_token_ids: 智能体 B 的 prompt token ID。
        store_dir: 共享 THOUGHTRELAY 存储目录的路径。
        store_key: 来自智能体 A 的存储 key（来自 ``compute_request_hash``）。
        sampling_params: vLLM ``SamplingParams``。
        model_id: 智能体 B 的 HuggingFace 模型 ID。
            如果未提供则从引擎自动检测。

    返回:
        vLLM ``RequestOutput`` 列表（与 ``engine.generate`` 相同）。
    """
    import torch
    import vllm

    projected = load_projected_embedding(store_dir, store_key)

    if projected is None:
        # 无 Rosetta 嵌入 — 从 token 正常生成
        return engine.generate(
            [vllm.TokensPrompt(prompt_token_ids=list(prompt_token_ids))],
            sampling_params,
        )

    # 检查引擎是否支持 prompt_embeds（在 vLLM 0.17+ 中默认启用）
    _prompt_embeds_ok = True
    try:
        _prompt_embeds_ok = getattr(
            engine.llm_engine.model_config, "enable_prompt_embeds", True,
        )
    except AttributeError:
        pass

    if not _prompt_embeds_ok:
        logger.warning(
            "Engine has enable_prompt_embeds=False — falling back to text-only "
            "generation. Rosetta projected embedding will not be used. "
            "Set enable_prompt_embeds=True when creating the engine to enable "
            "cross-model latent communication.",
        )
        return engine.generate(
            [vllm.TokensPrompt(prompt_token_ids=list(prompt_token_ids))],
            sampling_params,
        )

    # 从引擎自动检测模型 ID
    if model_id is None:
        try:
            model_id = engine.llm_engine.model_config.model
        except AttributeError:
            raise ValueError(
                "Cannot auto-detect model_id from engine. "
                "Pass model_id explicitly."
            )

    # 加载目标嵌入权重（首次调用后缓存）
    from .vllm_model_plugin import _load_target_model_weights
    embed_weight, _, _ = _load_target_model_weights(model_id)

    # 将 token ID 转换为嵌入
    prompt_embeds = embed_weight[prompt_token_ids]  # [seq_len, D]

    # 将投影嵌入前置为虚拟上下文 token
    proj = projected.to(torch.float32)
    if proj.dim() == 1:
        proj = proj.unsqueeze(0)  # [1, D]
    combined = torch.cat([proj, prompt_embeds.to(torch.float32)], dim=0)

    # 转换为引擎的数据类型（大多数现代模型为 bfloat16）
    try:
        engine_dtype = engine.llm_engine.model_config.dtype
    except AttributeError:
        engine_dtype = torch.bfloat16
    combined = combined.to(engine_dtype)

    return engine.generate(
        [{"prompt_embeds": combined}],
        sampling_params,
    )
