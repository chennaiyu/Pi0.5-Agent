from datetime import datetime, timedelta, timezone

import pytest
from pi05_agent_application.search_object import SearchObjectUseCase
from pi05_agent_core.domain import ReasonCode, SearchCandidate, TaskRequest, TaskState

from tests.fakes.providers import FakeNavigator, FakeParser, FakePlanner, FakeVision, observation


class Events:
    def __init__(self) -> None:
        self.items: list[object] = []

    def append(self, event: object) -> None:
        self.items.append(event)


def test_use_case_is_independent_from_ros() -> None:
    events = Events()
    navigator = FakeNavigator(["room-b"])
    use_case = SearchObjectUseCase(
        FakeParser(),
        FakePlanner([SearchCandidate("room-a", "map", 0, 0, 0), SearchCandidate("room-b", "map", 1, 0, 0)]),
        navigator,
        FakeVision([observation()]),
        events,
    )

    result = use_case.execute(TaskRequest("find cup"))

    assert result.success
    assert result.reason is ReasonCode.SUCCESS
    assert events.items[-1].state is TaskState.COMPLETE  # type: ignore[attr-defined]
    assert navigator.visited == ["room-a", "room-a", "room-b"]


def test_empty_goal_fails_with_invalid_goal() -> None:
    events = Events()
    use_case = SearchObjectUseCase(
        FakeParser(), FakePlanner([]), FakeNavigator([]), FakeVision([]), events
    )
    result = use_case.execute(TaskRequest("   "))
    assert not result.success
    assert result.reason is ReasonCode.INVALID_GOAL


def test_no_candidates_fails_deterministically() -> None:
    events = Events()
    use_case = SearchObjectUseCase(
        FakeParser(), FakePlanner([]), FakeNavigator([]), FakeVision([]), events
    )
    result = use_case.execute(TaskRequest("find cup"))
    assert not result.success
    assert result.reason is ReasonCode.NO_CANDIDATES


def test_low_confidence_observations_are_rejected() -> None:
    events = Events()
    use_case = SearchObjectUseCase(
        FakeParser(),
        FakePlanner([SearchCandidate("room-a", "map", 0, 0, 0)]),
        FakeNavigator(["room-a"]),
        FakeVision([observation(confidence=0.40)]),
        events,
        min_confidence=0.75,
    )
    result = use_case.execute(TaskRequest("find cup"))
    assert not result.success
    assert result.reason is ReasonCode.TARGET_NOT_FOUND
    assert len(result.observations) == 1


def test_cancellation_stops_execution() -> None:
    events = Events()
    use_case = SearchObjectUseCase(
        FakeParser(),
        FakePlanner([SearchCandidate("room-a", "map", 0, 0, 0)]),
        FakeNavigator(["room-a"]),
        FakeVision([observation()]),
        events,
    )
    result = use_case.execute(TaskRequest("find cup"), is_cancelled=lambda: True)
    assert not result.success
    assert result.reason is ReasonCode.CANCELLED
    assert events.items[-1].state is TaskState.CANCELLED  # type: ignore[attr-defined]


def test_timeout_stops_execution() -> None:
    events = Events()
    start = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    use_case = SearchObjectUseCase(
        FakeParser(),
        FakePlanner([SearchCandidate("room-a", "map", 0, 0, 0)]),
        FakeNavigator(["room-a"]),
        FakeVision([observation()]),
        events,
        clock=lambda: start + timedelta(seconds=60),
    )
    result = use_case.execute(TaskRequest("find cup", timeout_s=10.0, created_at=start))
    assert not result.success
    assert result.reason is ReasonCode.TIMEOUT


def test_invalid_min_confidence_raises() -> None:
    with pytest.raises(ValueError):
        SearchObjectUseCase(
            FakeParser(), FakePlanner([]), FakeNavigator([]), FakeVision([]), Events(),
            min_confidence=1.5,
        )
