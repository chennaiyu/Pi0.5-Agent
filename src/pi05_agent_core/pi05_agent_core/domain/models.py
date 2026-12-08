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
