"""THOUGHTRELAY 操作的轻量级可观测性数据类。

当 ``collect_metrics=True`` 时由 think()/generate() 返回。没有全局注册表，
没有累加器——调用方拥有指标，可以按需记录、聚合或丢弃。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DebugConfig:
    """THOUGHTRELAY 调试可观测性的配置。

    控制 ``thoughtrelay.think()`` 和 ``thoughtrelay.generate()`` 调用期间
    收集哪些诊断信息。作为 ``debug_config`` 参数传入::

        debug_config=DebugConfig()                # 健康诊断
        debug_config=DebugConfig(compare=True)    # 健康 + 文本基线
        debug_config=DebugConfig(step_tokens=5)   # 健康 + 每步 token

    属性:
        health: 收集传输健康诊断——NaN/Inf 检测、范数轨迹、投影指标、
            质量门结果。始终为 True；是调试可观测性的基础层级。
        compare: 生成纯文本基线并与潜在输出计算词汇重叠度。
            大约使生成时间翻倍。
        step_tokens: 在每个潜在步骤中通过 lm_head 投影解码前 k 个 token。
            显示模型在每个思考步骤中如果被迫输出会生成什么。
            设为 0 禁用。**尚未实现。**
        step_snapshots: 每 N 个潜在步骤从当前 KV-cache（只读）
            生成文本快照。设为 0 禁用。**尚未实现。**
    """

    health: bool = True
    compare: bool = False
    step_tokens: int = 0
    step_snapshots: int = 0



@dataclass
class TransferDiagnostics:
    """潜在传输的调试诊断信息。

    当向 ``thoughtrelay.think()`` 或 ``thoughtrelay.generate()`` 传入
    ``debug_config=DebugConfig()`` 时创建。关键问题（空输出、NaN/Inf）
    始终发出 ``RuntimeWarning``；这些字段仅在收集诊断信息时才填充。
    """

    # 始终开启的健康检查
    output_empty: bool = False
    has_nan: bool = False
    has_inf: bool = False
    output_length: int = 0

    # 上下文元数据
    transfer_mode: str = ""
    source_model: Optional[str] = None
    target_model: Optional[str] = None
    prompt_tokens: int = 0

    # 质量门（Rosetta Stone）
    quality_gate_passed: Optional[bool] = None
    quality_gate_reason: str = ""

    # 投影指标（debug_config，仅 Rosetta Stone）
    projection_method: str = ""
    hidden_state_norm: Optional[float] = None
    nearest_cos_sim: Optional[float] = None

    # 范数轨迹（debug_config，仅潜在模式）
    norm_trajectory: Optional[List[float]] = None

    # 对比模式（debug_config 且 compare=True）
    text_baseline_output: Optional[str] = None
    text_overlap: Optional[float] = None

    # 收集的警告
    warnings: List[str] = field(default_factory=list)

    # 可扩展 — 引擎特定或未来的诊断信息
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def healthy(self) -> bool:
        """如果没有检测到危险信号则返回 True。"""
        return (
            not self.output_empty
            and not self.has_nan
            and not self.has_inf
        )

    def summary(self) -> str:
        """单行状态字符串。"""
        parts = []
        if not self.healthy:
            flags = []
            if self.output_empty:
                flags.append("EMPTY_OUTPUT")
            if self.has_nan:
                flags.append("NaN")
            if self.has_inf:
                flags.append("Inf")
            parts.append("UNHEALTHY[" + ",".join(flags) + "]")
        else:
            parts.append("OK")

        if self.transfer_mode:
            parts.append(f"mode={self.transfer_mode}")
        if self.projection_method:
            parts.append(f"projection={self.projection_method}")
        if self.nearest_cos_sim is not None:
            parts.append(f"cos_sim={self.nearest_cos_sim:.3f}")
        if self.norm_trajectory:
            parts.append(f"norms=[{self.norm_trajectory[0]:.1f}..{self.norm_trajectory[-1]:.1f}]")
        if self.text_overlap is not None:
            parts.append(f"overlap={self.text_overlap:.0%}")
        if self.warnings:
            parts.append(f"warnings={len(self.warnings)}")

        return " | ".join(parts)


@dataclass
class ThinkMetrics:
    """在 thoughtrelay.think() 调用期间收集的指标。"""

    model: Optional[str] = None
    """用于思考的模型名称。"""

    steps: int = 0
    """请求的潜在思考步数。"""

    has_prior_context: bool = False
    """是否提供了先前的 THOUGHTRELAYContext。"""

    duration_s: float = 0.0
    """think() 的总挂钟时间（秒）。"""

    think_duration_s: float = 0.0
    """在 connector.think() 中花费的时间。"""

    diagnostics: Optional[TransferDiagnostics] = None
    """调试诊断信息（设置 debug_config 时填充）。"""


@dataclass
class GenerateMetrics:
    """在 generate() 调用期间收集的指标。"""

    model: Optional[str] = None
    """用于生成的模型名称。"""

    steps: int = 0
    """请求的潜在思考步数。"""

    has_prior_context: bool = False
    """是否从存储中获取了先前的上下文。"""

    stored: bool = False
    """结果是否已存储到 ContextStore 中。"""

    duration_s: float = 0.0
    """generate() 的总挂钟时间（秒）。"""

    think_duration_s: float = 0.0
    """在 connector.think() 中花费的时间。"""

    generate_duration_s: float = 0.0
    """在 connector.generate() 中花费的时间。"""

    diagnostics: Optional[TransferDiagnostics] = None
    """调试诊断信息（设置 debug_config 时填充）。"""

