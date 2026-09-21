from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from pi05_agent_core.domain import (
    ReasonCode, TaskEvent, TaskRequest, TaskResult, TaskState, TargetObservation,
)
from pi05_agent_core.ports import EventSink, GoalParser, NavigationPort, SearchPlanner, VisionPort


class TaskCancelled(Exception):
    pass


class SearchObjectUseCase:
    """Application boundary for FindObject; no ROS or vendor SDK dependency."""

    def __init__(
        self,
        parser: GoalParser,
        planner: SearchPlanner,
        navigator: NavigationPort,
        vision: VisionPort,
        events: EventSink,
        clock: Callable[[], datetime] | None = None,
        min_confidence: float = 0.75,
        max_navigation_attempts: int = 2,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        self._parser, self._planner = parser, planner
        self._navigator, self._vision, self._events = navigator, vision, events
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._min_confidence = min_confidence
        self._max_navigation_attempts = max_navigation_attempts

    def execute(self, request: TaskRequest, is_cancelled: Callable[[], bool] | None = None) -> TaskResult:
        cancelled = is_cancelled or (lambda: False)
        try:
            self._emit(request, TaskState.RECEIVED)
            if not request.natural_language_goal.strip():
                return self._fail(request, ReasonCode.INVALID_GOAL, "goal is empty")
            target = self._parser.parse(request.natural_language_goal)
            self._emit(request, TaskState.PARSED, target.label)
            candidates = tuple(self._planner.plan(target))
            if not candidates:
                return self._fail(request, ReasonCode.NO_CANDIDATES, "no search candidates")
            self._emit(request, TaskState.SEARCH_PLANNED, str(len(candidates)))
            observations: list[TargetObservation] = []
            for candidate in candidates:
                if cancelled():
                    raise TaskCancelled()
                if self._clock() >= request.deadline:
                    return self._fail(request, ReasonCode.TIMEOUT, "deadline exceeded")
                self._emit(request, TaskState.NAVIGATING, candidate.candidate_id)
                navigated = any(
                    self._navigator.navigate(candidate, request.timeout_s)
                    for _ in range(self._max_navigation_attempts)
                )
                if not navigated:
                    self._emit(request, TaskState.RECOVERING, ReasonCode.NAVIGATION_FAILED.value)
                    continue
                self._emit(request, TaskState.OBSERVING, candidate.candidate_id)
                found = tuple(self._vision.observe(target, request.timeout_s))
                observations.extend(found)
                verified = tuple(item for item in found if item.confidence >= self._min_confidence)
                if verified:
                    self._emit(request, TaskState.VERIFIED, verified[0].observation_id)
                    self._emit(request, TaskState.COMPLETE, ReasonCode.SUCCESS.value)
                    return TaskResult(True, ReasonCode.SUCCESS, verified, "target verified")
            return self._fail(request, ReasonCode.TARGET_NOT_FOUND, "search exhausted", observations)
        except TaskCancelled:
            return self._fail(request, ReasonCode.CANCELLED, "task cancelled")
        except (ValueError, RuntimeError) as exc:
            return self._fail(request, ReasonCode.INTERNAL_ERROR, str(exc))

    def _emit(self, request: TaskRequest, state: TaskState, detail: str = "") -> None:
        self._events.append(TaskEvent(request.task_id, state, self._clock(), detail))

    def _fail(self, request: TaskRequest, reason: ReasonCode, detail: str,
              observations: list[TargetObservation] | None = None) -> TaskResult:
        state = TaskState.CANCELLED if reason is ReasonCode.CANCELLED else TaskState.FAILED
        self._emit(request, state, detail)
        return TaskResult(False, reason, tuple(observations or ()), detail)
