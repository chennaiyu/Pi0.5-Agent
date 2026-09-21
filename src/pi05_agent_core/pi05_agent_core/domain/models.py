from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import uuid4


class TaskState(str, Enum):
    RECEIVED = "RECEIVED"
    PARSED = "PARSED"
    SEARCH_PLANNED = "SEARCH_PLANNED"
    NAVIGATING = "NAVIGATING"
    OBSERVING = "OBSERVING"
    VERIFIED = "VERIFIED"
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
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


@dataclass(frozen=True)
class TaskRequest:
    natural_language_goal: str
    task_id: str = field(default_factory=lambda: str(uuid4()))
    timeout_s: float = 300.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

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
