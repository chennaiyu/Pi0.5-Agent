from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ..domain import (
    SearchCandidate,
    TargetObservation,
    TargetSpec,
    TaskFeedback,
    TaskType,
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


class WorldMemoryPort(Protocol):
    """Short-term spatial memory mapping observed targets to zones and 3D poses."""

    def remember(self, zone: str, observation: TargetObservation) -> None: ...

    def recall(
        self, target: TargetSpec, max_age_s: float
    ) -> tuple[str, TargetObservation] | None: ...

    def snapshot(self) -> Sequence[tuple[str, TargetObservation]]: ...


class EventSink(Protocol):
    def append(self, event: object) -> None: ...


class FeedbackSink(Protocol):
    def publish(self, feedback: TaskFeedback) -> None: ...
