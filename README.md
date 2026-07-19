# ThoughtRelay

ThoughtRelay 是一个用于在 LLM Agent 之间传递 KV-cache 和注意力状态的 Python SDK，目标是在兼容模型间实现低开销的潜在状态交接，并支持跨模型投影、压缩和跨进程传输。

> 项目目前处于 Alpha 阶段，协议和 API 仍可能调整。

## 主要能力

- `think()` / `generate()` 高层 API
- KV-cache、隐藏状态和注意力状态序列化
- 模型与 Tokenizer 兼容性握手
- zstd 压缩与二进制线路格式
- Hugging Face、vLLM、llama.cpp 和 Ollama 连接器
- Rosetta 跨模型校准、投影和质量评估
- HTTP/2 传输与 FastAPI 服务端
- LangChain、CrewAI 和 AutoGen 集成

## 安装

基础协议层：

```bash
python -m pip install -e .
```

按使用的推理引擎安装可选依赖：

```bash
python -m pip install -e ".[hf]"
python -m pip install -e ".[vllm]"
python -m pip install -e ".[llamacpp]"
python -m pip install -e ".[server]"
```

需要 Python 3.10+。部分连接器需要 CUDA、PyTorch 或本地推理引擎，请按目标环境选择安装。

## 快速开始

```python
import thoughtrelay
from thoughtrelay import OllamaConnector

connector = OllamaConnector.from_ollama("qwen2.5:7b")

context = thoughtrelay.think(
    "分析这个问题的解题思路",
    model=connector,
    steps=20,
)

answer = thoughtrelay.generate(
    "给出最终答案",
    model=connector,
    context=context,
)

print(answer)
```

运行不依赖外部模型下载的最小演示：

```bash
python -m pip install -e ".[hf]"
python examples/quickstart.py
```

## 跨进程传输

```python
wire = context.to_bytes(session_id="demo", source_agent_id="agent-a")
restored = thoughtrelay.THOUGHTRELAYContext.from_bytes(wire, device="cpu")
```

同模型交接可以直接复用缓存；跨模型交接需要先校准并验证投影质量。

## 项目结构

```text
ThoughtRelay/
├─ src/thoughtrelay/   # SDK、协议、连接器与投影实现
├─ proto/              # 协议定义
├─ examples/           # 快速开始与跨进程示例
├─ benchmarks/         # 性能评估
├─ notebooks/          # 实验笔记
└─ docs/               # 集成与基准文档
```

## 文档

- [vLLM 集成](docs/VLLM_INTEGRATION.md)
- [Agent 框架集成](docs/FRAMEWORK_INTEGRATION.md)
- [基准说明](docs/BENCHMARKS.md)

## 构建包

```bash
python -m pip install build twine
python -m build
twine check dist/*
```

发布前请确认版本、许可证元数据和所有可选依赖在目标 Python 版本上通过验证。
