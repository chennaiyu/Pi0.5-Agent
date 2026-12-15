from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any
from uuid import uuid4


class TaskType(str, Enum):
    """High-level task types supported by the autonomy orchestrator."""

    FIND_OBJECT = "FIND_OBJECT"
    NAVIGATE_TO_ZONE = "NAVIGATE_TO_ZONE"
    INSPECT_SCENE = "INSPECT_SCENE"
    PICK_OBJECT = "PICK_OBJECT"


class TaskState(str, Enum):
    RECEIVED = "RECEIVED"
    PARSED = "PARSED"
    SEARCH_PLANNED = "SEARCH_PLANNED"
    NAVIGATING = "NAVIGATING"
    OBSERVING = "OBSERVING"
    VERIFIED = "VERIFIED"
    MANIPULATING = "MANIPULATING"
    RECOVERING = "RECOVERING"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ReasonCode(str, Enum):
    SUCCESS = "SUCCESS"
    INVALID_GOAL = "INVALID_GOAL"
    NO_CANDIDATES = "NO_CANDIDATES"
    NAVIGATION_FAILED = "NAVIGATION_FAILED"
    TARGET_NOT_FOUND = "TARGET_NOT_FOUND"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    CAPABILITY_DISABLED = "CAPABILITY_DISABLED"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


@dataclass(frozen=True)
class TaskRequest:
    natural_language_goal: str
    task_id: str = field(default_factory=lambda: str(uuid4()))
    timeout_s: float = 300.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    task_type: TaskType | None = None

    @property
    def deadline(self) -> datetime:
        return self.created_at + timedelta(seconds=self.timeout_s)


@dataclass(frozen=True)
class TargetSpec:
    label: str
    attributes: Mapping[str, str] = field(default_factory=dict)
    location_hint: str | None = None


@dataclass(frozen=True)
class SearchCandidate:
    candidate_id: str
    frame_id: str
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class TargetObservation:
    observation_id: str
    label: str
    confidence: float
    frame_id: str
    x: float
    y: float
    z: float
    source_timestamp: datetime
    attributes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskResult:
    success: bool
    reason: ReasonCode
    observations: tuple[TargetObservation, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class TaskEvent:
    task_id: str
    state: TaskState
    at: datetime
    detail: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskFeedback:
    """Real-time progress feedback aligned with FindObject.action Feedback."""

    task_id: str
    state: TaskState
    progress: float
    current_location: str = ""
    attempts: int = 0
    detail: str = ""


@dataclass(frozen=True)
class SafetyPolicy:
    """Explicit runtime capability and safety gate before issuing actuator commands."""

    allow_navigation: bool = True
    allow_manipulation: bool = False
    max_linear_speed_mps: float = 0.9
    max_angular_speed_rps: float = 1.8
    memory_ttl_s: float = 600.0


@dataclass(frozen=True)
class AgentCapabilities:
    """Published runtime capabilities aligned with GetCapabilities.srv."""

    capabilities: tuple[str, ...]
    enabled_tools: tuple[str, ...]
    manipulation_allowed: bool = False


@dataclass(frozen=True)
class ToolSpec:
    """JSON-Schema tool specification exposed by the RUA Robot Harness."""

    name: str
    description: str
    parameters_schema: Mapping[str, Any]
    requires_navigation: bool = False
    requires_manipulation: bool = False

    def to_openai_tool(self) -> dict[str, Any]:
        """Export tool definition in standard OpenAI/Qwen/DeepSeek function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters_schema),
            },
        }


@dataclass(frozen=True)
class ToolCall:
    """Single structured tool invocation proposed by an RUA policy."""

    call_id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    """Structured outcome returned to the RUA policy after tool execution."""

    call_id: str
    name: str
    success: bool
    output: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""
    latency_ms: float = 0.0


@dataclass(frozen=True)
class AgentStep:
    """Auditable ReAct step capturing policy thought, tool call, and tool result."""

    step_index: int
    thought: str
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None


@dataclass(frozen=True)
class PolicyDecision:
    """Next action returned by an RUAPolicyPort (either a tool call or task termination)."""

    thought: str
    tool_call: ToolCall | None = None
    finish: bool = False
    success: bool = False
    reason: ReasonCode = ReasonCode.SUCCESS
    detail: str = ""


@dataclass(frozen=True)
class RUARunMetrics:
    """Quantitative metrics collected during a RUA episode for benchmarking and ablation."""

    total_steps: int
    tool_calls: int
    policy_calls: int
    total_latency_ms: float
    memory_hits: int = 0
    memory_invalidations: int = 0
    recoveries: int = 0


@dataclass(frozen=True)
class RUARunResult:
    """Full output of an RUA episode including domain TaskResult, ReAct trace, and metrics."""

    task_result: TaskResult
    trace: tuple[AgentStep, ...]
    metrics: RUARunMetrics


class RelationType(str, Enum):
    """Spatial and semantic relation types in a dynamic 3D scene graph."""

    ON = "ON"
    INSIDE = "INSIDE"
    HOLDING = "HOLDING"
    NEAR = "NEAR"


@dataclass(frozen=True)
class SceneEdge:
    """Directed relation edge between entities in the 3D scene graph."""

    source_id: str
    relation: RelationType
    target_id: str
    updated_at: datetime


@dataclass(frozen=True)
class SkillOutcome:
    """Structured result returned by any pluggable SkillPort execution."""

    success: bool
    skill_name: str
    detail: str = ""
    postcondition_verified: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)
