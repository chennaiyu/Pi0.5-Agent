from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from ..domain import (
    AgentCapabilities,
    AgentStep,
    PolicyDecision,
    SearchCandidate,
    SkillOutcome,
    TargetObservation,
    TargetSpec,
    TaskFeedback,
    TaskType,
    ToolSpec,
)


class GoalParser(Protocol):
    def parse(self, natural_language_goal: str) -> TargetSpec: ...


class IntentClassifier(Protocol):
    def classify(self, natural_language_goal: str) -> TaskType: ...


class SearchPlanner(Protocol):
    def plan(self, target: TargetSpec) -> Sequence[SearchCandidate]: ...


class NavigationPort(Protocol):
    def navigate(self, candidate: SearchCandidate, timeout_s: float) -> bool: ...


class VisionPort(Protocol):
    def observe(self, target: TargetSpec, timeout_s: float) -> Sequence[TargetObservation]: ...


class ManipulationPort(Protocol):
    """Phase 2 manipulation / VLA policy seam, gated by SafetyPolicy.allow_manipulation."""

    def pick(self, observation: TargetObservation, timeout_s: float) -> bool: ...


class SkillPort(Protocol):
    """Generalized pluggable robot skill interface (pick, place, open, push, VLA skill, etc.)."""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def parameters_schema(self) -> Mapping[str, Any]: ...

    @property
    def requires_manipulation(self) -> bool: ...

    def execute(
        self, arguments: Mapping[str, Any], timeout_s: float
    ) -> SkillOutcome: ...


class WorldMemoryPort(Protocol):
    """Short-term spatial memory mapping observed targets to zones and 3D poses."""

    def remember(self, zone: str, observation: TargetObservation) -> None: ...

    def recall(
        self, target: TargetSpec, max_age_s: float
    ) -> tuple[str, TargetObservation] | None: ...

    def invalidate(self, zone: str, label: str) -> int: ...

    def snapshot(self) -> Sequence[tuple[str, TargetObservation]]: ...


class RUAPolicyPort(Protocol):
    """High-level RUA reasoning policy selecting tool calls or terminating the episode."""

    def decide(
        self,
        *,
        goal: str,
        tool_specs: Sequence[ToolSpec],
        trace: Sequence[AgentStep],
        capabilities: AgentCapabilities,
    ) -> PolicyDecision: ...


class EventSink(Protocol):
    def append(self, event: object) -> None: ...


class FeedbackSink(Protocol):
    def publish(self, feedback: TaskFeedback) -> None: ...
