from collections.abc import Sequence
from datetime import datetime, timezone

from pi05_agent_core.domain import SearchCandidate, TargetObservation, TargetSpec


class FakeParser:
    def parse(self, text: str) -> TargetSpec:
        if not text.strip():
            raise ValueError("empty goal")
        return TargetSpec(label=text.split()[0])


class FakePlanner:
    def __init__(self, candidates: Sequence[SearchCandidate]) -> None:
        self.candidates = tuple(candidates)

    def plan(self, target: TargetSpec) -> Sequence[SearchCandidate]:
        return self.candidates


class FakeNavigator:
    def __init__(self, successful: Sequence[str]) -> None:
        self.successful = set(successful)
        self.visited: list[str] = []

    def navigate(self, candidate: SearchCandidate, timeout_s: float) -> bool:
        self.visited.append(candidate.candidate_id)
        return candidate.candidate_id in self.successful


class FakeVision:
    def __init__(self, observations: Sequence[TargetObservation]) -> None:
        self.observations = tuple(observations)

    def observe(self, target: TargetSpec, timeout_s: float) -> Sequence[TargetObservation]:
        return self.observations


def observation(confidence: float = 0.95) -> TargetObservation:
    return TargetObservation("obs-1", "cup", confidence, "map", 1.0, 2.0, 0.8, datetime.now(timezone.utc))
