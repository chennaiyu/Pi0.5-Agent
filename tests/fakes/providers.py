from collections.abc import Sequence
from datetime import datetime, timezone

from pi05_agent_core.domain import (
    SearchCandidate,
    TargetObservation,
    TargetSpec,
    TaskFeedback,
)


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


class RecordingEvents:
    """In-memory EventSink capturing emitted TaskEvents for assertions."""

    def __init__(self) -> None:
        self.items: list[object] = []

    def append(self, event: object) -> None:
        self.items.append(event)


class RecordingFeedback:
    """In-memory FeedbackSink capturing TaskFeedback updates for assertions."""

    def __init__(self) -> None:
        self.items: list[TaskFeedback] = []

    def publish(self, feedback: TaskFeedback) -> None:
        self.items.append(feedback)


def apartment_waypoints() -> tuple[list[SearchCandidate], dict[str, str]]:
    """Standard 4-room MuJoCo apartment waypoints (living_room first to stress distractor rejection)."""
    candidates = [
        SearchCandidate("living_room_table", "map", 1.55, -1.85, -0.50),
        SearchCandidate("kitchen_table", "map", 1.55, 1.85, 0.50),
        SearchCandidate("study_desk", "map", -1.55, 1.85, 2.64),
        SearchCandidate("bedroom_table", "map", -1.55, -1.85, -2.64),
    ]
    zones = {
        "living_room_table": "living_room",
        "kitchen_table": "kitchen",
        "study_desk": "study",
        "bedroom_table": "bedroom",
    }
    return candidates, zones


def observation(confidence: float = 0.95) -> TargetObservation:
    return TargetObservation(
        "obs-1", "cup", confidence, "map", 1.0, 2.0, 0.8, datetime.now(timezone.utc)
    )
