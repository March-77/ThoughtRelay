"""THOUGHTRELAY 握手协商协议。

Agent 交换 HelloMessage 以确定通信模式：
- 相同模型（哈希匹配或系列+结构匹配）→ LATENT
- 不同模型 → JSON 回退
"""

import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .errors import HandshakeError
from .types import CommunicationMode, ModelIdentity, SessionInfo

logger = logging.getLogger(__name__)


@dataclass
class HelloMessage:
    """THOUGHTRELAY 握手期间交换的消息。"""

    agent_id: str = ""
    thoughtrelay_version: str = "0.1.0"
    identity: Optional[ModelIdentity] = None
    capabilities: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "agent_id": self.agent_id,
            "thoughtrelay_version": self.thoughtrelay_version,
            "capabilities": self.capabilities,
        }
        if self.identity:
            d["identity"] = self.identity.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HelloMessage":
        identity = None
        if "identity" in d:
            identity = ModelIdentity.from_dict(d["identity"])
        return cls(
            agent_id=d.get("agent_id", ""),
            thoughtrelay_version=d.get("thoughtrelay_version", "0.1.0"),
            identity=identity,
            capabilities=d.get("capabilities", {}),
        )


def compute_model_hash(config: Dict[str, Any]) -> str:
    """计算模型配置的确定性 SHA-256 哈希。

    参数:
        config: 模型配置字典（来自 HuggingFace config.to_dict()）。

    返回:
        十六进制编码的 SHA-256 哈希字符串。
    """
    # 排序键以实现确定性序列化
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_tokenizer_hash(tokenizer: Any) -> str:
    """计算 tokenizer 词表的确定性 SHA-256 哈希。

    具有相同词表（相同的 token→id 映射）的两个 tokenizer 会产生
    相同的哈希值，从而支持基于词表的跨模型投影。

    参数:
        tokenizer: 具有 get_vocab() 方法的 tokenizer，或支持 items() 的类字典对象。

    返回:
        十六进制编码的 SHA-256 哈希字符串。
    """
    if hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
    elif hasattr(tokenizer, "items"):
        vocab = dict(tokenizer)
    else:
        return ""

    # 按 token 字符串排序以实现确定性顺序
    canonical = json.dumps(sorted(vocab.items()), separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extract_model_identity(
    model_or_config: Any,
    tokenizer: Any = None,
) -> ModelIdentity:
    """从 HuggingFace 模型、配置或字典中提取 ModelIdentity。

    参数:
        model_or_config: 以下之一：
            - HuggingFace PreTrainedModel
            - HuggingFace PretrainedConfig
            - 包含模型配置字段的字典
        tokenizer: 可选的 tokenizer，用于计算 tokenizer_hash
                   以支持基于词表的跨模型投影。

    返回:
        从配置中填充字段的 ModelIdentity。
    """
    config_dict: Dict[str, Any]

    if isinstance(model_or_config, dict):
        config_dict = model_or_config
    elif hasattr(model_or_config, "config"):
        # PreTrainedModel
        config_dict = model_or_config.config.to_dict()
    elif hasattr(model_or_config, "to_dict"):
        # PretrainedConfig
        config_dict = model_or_config.to_dict()
    else:
        raise HandshakeError(
            f"Cannot extract model identity from {type(model_or_config).__name__}"
        )

    # 从 model_type 或 architectures 中提取模型系列
    model_family = config_dict.get("model_type", "")

    # 从 _name_or_path 中提取 model_id
    model_id = config_dict.get("_name_or_path", "")

    # 计算哈希
    model_hash = compute_model_hash(config_dict)

    # 如果提供了 tokenizer 则计算 tokenizer 哈希
    tok_hash = ""
    if tokenizer is not None:
        tok_hash = compute_tokenizer_hash(tokenizer)

    # 标准键名，附带 GPT-2 回退键名（n_embd, n_layer, n_head）
    hidden_dim = config_dict.get("hidden_size", 0) or config_dict.get("n_embd", 0)
    num_layers = config_dict.get("num_hidden_layers", 0) or config_dict.get("n_layer", 0)
    num_heads = config_dict.get("num_attention_heads", 0) or config_dict.get("n_head", 0)
    num_kv_heads = config_dict.get("num_key_value_heads", num_heads)
    head_dim = config_dict.get("head_dim", 0) or (
        hidden_dim // num_heads if num_heads > 0 else 0
    )

    return ModelIdentity(
        model_family=model_family,
        model_id=model_id,
        model_hash=model_hash,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokenizer_hash=tok_hash,
    )


class CompatibilityResolver:
    """根据两个 Agent 的身份信息解析通信模式。"""

    @staticmethod
    def resolve(
        local: ModelIdentity,
        remote: ModelIdentity,
        source_tokenizer: Any = None,
        target_tokenizer: Any = None,
    ) -> SessionInfo:
        """根据模型身份确定通信模式。

        解析规则（按顺序）：
            1. model_hash 匹配 → LATENT（相同模型）
            2. model_family + hidden_dim + num_layers 匹配 → LATENT（结构匹配）
            3. 共享 tokenizer_hash → LATENT（基于词表，thoughtrelay_map_id="vocab:..."）
            4. 存在 Rosetta Stone .thoughtrelay-map 文件 → LATENT（已预校准）
            5. 通过 tokenizer 对象发现词表重叠 → LATENT（约 360ms 一次性计算）
            6. 其他情况 → JSON

        参数:
            local: 本地 Agent 的模型身份。
            remote: 远程 Agent 的模型身份。
            source_tokenizer: 可选的源 tokenizer 对象（必须有
                get_vocab()）。启用规则 5 的词表重叠发现。
            target_tokenizer: 可选的目标 tokenizer 对象（必须有
                get_vocab()）。启用规则 5 的词表重叠发现。

        返回:
            包含 session_id 和已解析模式的 SessionInfo。
        """
        session_id = uuid.uuid4().hex

        mode = CommunicationMode.JSON  # 默认值
        thoughtrelay_map_id = ""
        resolution_path = "json_fallback"

        if local.model_hash and remote.model_hash and local.model_hash == remote.model_hash:
            mode = CommunicationMode.LATENT
            resolution_path = "hash_match"
            logger.debug("Handshake: hash_match (hash=%s)", local.model_hash[:16])
        elif (
            local.model_family
            and local.model_family == remote.model_family
            and local.hidden_dim > 0
            and local.hidden_dim == remote.hidden_dim
            and local.num_layers > 0
            and local.num_layers == remote.num_layers
        ):
            mode = CommunicationMode.LATENT
            resolution_path = "structural_match"
            logger.debug(
                "Handshake: structural_match (family=%s dim=%d layers=%d)",
                local.model_family, local.hidden_dim, local.num_layers,
            )

        # 检查共享 tokenizer（基于词表的投影）
        if (
            mode == CommunicationMode.JSON
            and local.tokenizer_hash
            and remote.tokenizer_hash
            and local.tokenizer_hash == remote.tokenizer_hash
        ):
            mode = CommunicationMode.LATENT
            thoughtrelay_map_id = f"vocab:{local.tokenizer_hash[:16]}"
            resolution_path = "shared_tokenizer"
            logger.debug("Handshake: shared_tokenizer (hash=%s)", local.tokenizer_hash[:16])

        # 在回退到 JSON 之前检查 Rosetta Stone 映射文件
        if mode == CommunicationMode.JSON and local.model_hash and remote.model_hash:
            from .rosetta.registry import find_map, map_id
            if find_map(local.model_hash, remote.model_hash):
                mode = CommunicationMode.LATENT
                thoughtrelay_map_id = map_id(local.model_hash, remote.model_hash)
                resolution_path = "thoughtrelay_map_file"
                logger.debug("Handshake: thoughtrelay_map_file (id=%s)", thoughtrelay_map_id)

        # 规则 5：词表重叠（轻量计数，不需要 torch）
        if (
            mode == CommunicationMode.JSON
            and source_tokenizer is not None
            and target_tokenizer is not None
        ):
            from .rosetta.calibrate import _count_vocab_overlap
            overlap_count = _count_vocab_overlap(source_tokenizer, target_tokenizer)
            if overlap_count > 0:
                mode = CommunicationMode.LATENT
                thoughtrelay_map_id = f"vocab_overlap:{overlap_count}"
                resolution_path = "vocab_overlap"
                logger.debug(
                    "Handshake: vocab_overlap (%d shared tokens)", overlap_count,
                )

        if resolution_path == "json_fallback":
            logger.debug(
                "Handshake: json_fallback (local=%s remote=%s)",
                local.model_id, remote.model_id,
            )

        logger.info(
            "Handshake resolved: path=%s mode=%s local=%s remote=%s",
            resolution_path, mode.name, local.model_id, remote.model_id,
        )

        return SessionInfo(
            session_id=session_id,
            mode=mode,
            local_identity=local,
            remote_identity=remote,
            thoughtrelay_map_id=thoughtrelay_map_id,
            resolution_path=resolution_path,
        )
