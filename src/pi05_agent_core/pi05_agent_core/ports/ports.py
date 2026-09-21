from __future__ import annotations

from typing import Protocol, Sequence

from ..domain import SearchCandidate, TargetObservation, TargetSpec


class GoalParser(Protocol):
    def parse(self, natural_language_goal: str) -> TargetSpec: ...


class SearchPlanner(Protocol):
    def plan(self, target: TargetSpec) -> Sequence[SearchCandidate]: ...


class NavigationPort(Protocol):
    def navigate(self, candidate: SearchCandidate, timeout_s: float) -> bool: ...


class VisionPort(Protocol):
    def observe(self, target: TargetSpec, timeout_s: float) -> Sequence[TargetObservation]: ...


class EventSink(Protocol):
    def append(self, event: object) -> None: ...
