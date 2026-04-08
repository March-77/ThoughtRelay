"""THOUGHTRELAY 用于 Ollama 管理的 GGUF 模型的连接器。

将 Ollama 模型名称（例如 ``"qwen2.5:7b"``）解析为磁盘上的
GGUF blob 路径，自动从 Ollama 服务器卸载模型以释放显存，
然后将所有推理委托给 :class:`LlamaCppConnector`。

用法::

    from thoughtrelay.connectors.ollama import OllamaConnector

    connector = OllamaConnector.from_ollama("qwen2.5:7b")
    context = connector.think("Analyze this problem", steps=10)
    answer = connector.generate("Solve step by step", context=context)

跨模型::

    researcher = OllamaConnector.from_ollama("qwen2.5:7b")
    solver = OllamaConnector.from_ollama("llama3.2:3b")
    context = researcher.think("Analyze this", steps=10)
    answer = solver.generate("Solve it", context=context,
                             source=researcher, cross_model=True)

需要: ``pip install thoughtrelay[ollama]``（与 ``thoughtrelay[llamacpp]`` 相同依赖）
"""

import json
import logging
import os
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from .llamacpp import LlamaCppConnector

logger = logging.getLogger(__name__)

# 短模型名称的默认 Ollama 注册中心和命名空间
_DEFAULT_REGISTRY = "registry.ollama.ai"
_DEFAULT_NAMESPACE = "library"

# Ollama manifest 中的 GGUF 模型层媒体类型
_MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"


# ---------------------------------------------------------------------------
# Ollama 模型名称 → GGUF 路径解析
# ---------------------------------------------------------------------------


def _get_models_dir() -> Path:
    """返回 Ollama 模型目录。"""
    env = os.environ.get("OLLAMA_MODELS")
    if env:
        return Path(env)
    return Path.home() / ".ollama" / "models"


def resolve_ollama_model(model_name: str) -> str:
    """将 Ollama 模型名称解析为磁盘上的 GGUF blob 路径。

    支持短名称（``"qwen2.5:7b"``）、无标签的裸名称
    （``"qwen2.5"`` → 标签 ``"latest"``）和完全限定名称
    （``"registry.ollama.ai/library/qwen2.5:7b"``）。

    参数:
        model_name: Ollama 模型名称。

    返回:
        GGUF blob 文件的绝对路径。

    异常:
        FileNotFoundError: 如果模型未下载或 blob 缺失。
        ValueError: 如果 manifest 不包含模型层。
    """
    models_dir = _get_models_dir()
    name, tag = _parse_model_name(model_name)

    manifest_path = (
        models_dir / "manifests" / _DEFAULT_REGISTRY / _DEFAULT_NAMESPACE
        / name / tag
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Ollama model '{model_name}' not found at {manifest_path}. "
            f"Run: ollama pull {model_name}"
        )

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    # 查找 GGUF 模型层
    digest = None
    for layer in manifest.get("layers", []):
        if layer.get("mediaType") == _MODEL_MEDIA_TYPE:
            digest = layer.get("digest", "")
            break

    if not digest:
        raise ValueError(
            f"No model layer (mediaType={_MODEL_MEDIA_TYPE}) found in "
            f"manifest for '{model_name}'. Available layers: "
            f"{[layer.get('mediaType') for layer in manifest.get('layers', [])]}"
        )

    # 将摘要 sha256:abc... 转换为 blob 路径 sha256-abc...
    blob_name = digest.replace(":", "-")
    blob_path = models_dir / "blobs" / blob_name

    if not blob_path.exists():
        raise FileNotFoundError(
            f"GGUF blob not found at {blob_path}. "
            f"The Ollama model store may be corrupted. "
            f"Try: ollama pull {model_name}"
        )

    return str(blob_path.resolve())


def _parse_model_name(model_name: str) -> tuple:
    """将 Ollama 模型名称解析为 (name, tag)。

    示例:
        "qwen2.5"                                      → ("qwen2.5", "latest")
        "qwen2.5:7b"                                   → ("qwen2.5", "7b")
        "registry.ollama.ai/library/qwen2.5:7b"        → ("qwen2.5", "7b")
    """
    # 去除已知的注册中心/命名空间前缀
    prefixes = [
        f"{_DEFAULT_REGISTRY}/{_DEFAULT_NAMESPACE}/",
        f"{_DEFAULT_NAMESPACE}/",
    ]
    for prefix in prefixes:
        if model_name.startswith(prefix):
            model_name = model_name[len(prefix):]
            break

    # 分割 name:tag
    if ":" in model_name:
        name, tag = model_name.rsplit(":", 1)
    else:
        name, tag = model_name, "latest"

    return name, tag


# ---------------------------------------------------------------------------
# Ollama 服务器交互（尽力而为，所有失败都是非致命的）
# ---------------------------------------------------------------------------


def _get_ollama_host() -> str:
    """返回 Ollama API 基础 URL。"""
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host.rstrip("/")


def is_ollama_running() -> bool:
    """检查 Ollama 服务器是否可达。"""
    try:
        url = f"{_get_ollama_host()}/api/version"
        req = Request(url, method="GET")
        with urlopen(req, timeout=2):
            return True
    except (URLError, OSError, ValueError):
        return False


def is_model_loaded(model_name: str) -> bool:
    """检查模型当前是否在 Ollama 服务器中加载。"""
    try:
        url = f"{_get_ollama_host()}/api/ps"
        req = Request(url, method="GET")
        with urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read())

        name, tag = _parse_model_name(model_name)
        name_lower = name.lower()
        tag_lower = tag.lower()
        target_variants = {
            f"{name_lower}:{tag_lower}",
            f"{_DEFAULT_NAMESPACE}/{name_lower}:{tag_lower}",
        }
        if tag_lower == "latest":
            target_variants.add(name_lower)
            target_variants.add(f"{_DEFAULT_NAMESPACE}/{name_lower}")

        for entry in data.get("models", []):
            entry_name = entry.get("name", "").lower()
            if entry_name in target_variants or entry_name.startswith(f"{name_lower}:"):
                return True

        return False
    except (URLError, OSError, ValueError, KeyError):
        return False


def unload_model(model_name: str) -> bool:
    """从 Ollama 服务器卸载模型以释放显存。

    使用文档中的 ``keep_alive=0`` 机制。
    """
    try:
        url = f"{_get_ollama_host()}/api/generate"
        body = json.dumps({
            "model": model_name,
            "prompt": "",
            "keep_alive": 0,
        }).encode()
        req = Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        with urlopen(req, timeout=10):
            pass
        logger.info("Unloaded '%s' from Ollama server", model_name)
        return True
    except (URLError, OSError, ValueError) as e:
        logger.warning("Failed to unload '%s' from Ollama: %s", model_name, e)
        return False


# ---------------------------------------------------------------------------
# 连接器
# ---------------------------------------------------------------------------


class OllamaConnector(LlamaCppConnector):
    """THOUGHTRELAY 用于 Ollama 管理的 GGUF 模型的连接器。

    将 Ollama 模型名称（例如 ``"qwen2.5:7b"``）解析为磁盘上的
    GGUF blob 路径，自动从 Ollama 服务器卸载模型以释放显存，
    然后将所有推理委托给 :class:`LlamaCppConnector`。

    自动卸载是非破坏性的：Ollama 会在下一次 API 请求时
    自动重新加载模型。
    """

    def __init__(
        self,
        model_name: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        verbose: bool = False,
        auto_unload: bool = True,
        **kwargs: Any,
    ):
        self._ollama_model_name = model_name
        self._auto_unload = auto_unload

        # 步骤 1：将 Ollama 名称解析为 GGUF blob 路径
        gguf_path = resolve_ollama_model(model_name)
        logger.info(
            "Resolved Ollama model '%s' → %s", model_name, gguf_path,
        )

        # 步骤 2：如果 Ollama 服务器正在运行则自动卸载
        if auto_unload and is_ollama_running():
            if is_model_loaded(model_name):
                logger.info(
                    "Unloading '%s' from Ollama server to free VRAM",
                    model_name,
                )
                unload_model(model_name)

        # 步骤 3：委托给 LlamaCppConnector
        super().__init__(
            model_path=gguf_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            **kwargs,
        )

    @classmethod
    def from_ollama(
        cls,
        model_name: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        verbose: bool = False,
        auto_unload: bool = True,
        **kwargs: Any,
    ) -> "OllamaConnector":
        """加载 Ollama 模型用于隐式通信。

        将模型名称解析为 GGUF blob，可选地从 Ollama 服务器卸载，
        并通过 llama-cpp-python 加载。

        参数:
            model_name: Ollama 模型名称（例如 ``"qwen2.5:7b"``）。
            n_ctx: 上下文窗口大小（默认: 4096）。
            n_gpu_layers: 卸载到 GPU 的层数（-1 = 全部）。
            verbose: 启用 llama.cpp 日志。
            auto_unload: 加载前从 Ollama 服务器卸载模型
                以避免双重内存使用（默认: True）。

        返回:
            OllamaConnector 实例。
        """
        return cls(
            model_name=model_name,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            auto_unload=auto_unload,
            **kwargs,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        verbose: bool = False,
        auto_unload: bool = True,
        **kwargs: Any,
    ) -> "OllamaConnector":
        """:meth:`from_ollama` 的别名（ABC 兼容性）。"""
        return cls.from_ollama(
            model_name=model_name,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            auto_unload=auto_unload,
            **kwargs,
        )

    def get_model_identity(self):
        """使用 Ollama 名称（而非 blob 路径）返回模型身份。"""
        from ..types import ModelIdentity
        return ModelIdentity(
            model_id=self._ollama_model_name,
            hidden_dim=self._n_embd,
            num_layers=self._n_layer or 0,
        )

    @staticmethod
    def list_models() -> list:
        """列出本地可用的 Ollama 模型。

        返回:
            包含 ``name`` 和 ``gguf_path`` 键的字典列表，
            或如果模型目录不存在则返回空列表。
        """
        models_dir = _get_models_dir()
        manifests_dir = (
            models_dir / "manifests" / _DEFAULT_REGISTRY / _DEFAULT_NAMESPACE
        )
        if not manifests_dir.exists():
            return []

        results = []
        for model_dir in sorted(manifests_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            for tag_file in sorted(model_dir.iterdir()):
                if tag_file.is_dir():
                    continue
                name = f"{model_dir.name}:{tag_file.name}"
                try:
                    path = resolve_ollama_model(name)
                    results.append({"name": name, "gguf_path": path})
                except (FileNotFoundError, ValueError):
                    pass
        return results
