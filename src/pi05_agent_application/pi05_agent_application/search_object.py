from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from pi05_agent_core.domain import (
    ReasonCode,
    TargetObservation,
    TargetSpec,
    TaskRequest,
    TaskResult,
    TaskState,
)
from pi05_agent_core.ports import (
    EventSink,
    FeedbackSink,
    GoalParser,
    NavigationPort,
    SearchPlanner,
    VisionPort,
    WorldMemoryPort,
)

from ._telemetry import TaskTelemetryEmitter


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
        *,
        memory: WorldMemoryPort | None = None,
        feedback: FeedbackSink | None = None,
        memory_ttl_s: float = 600.0,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        self._parser, self._planner = parser, planner
        self._navigator, self._vision = navigator, vision
        self._telemetry = TaskTelemetryEmitter(events, feedback, clock)
        self._min_confidence = min_confidence
        self._max_navigation_attempts = max_navigation_attempts
        self._memory = memory
        self._memory_ttl_s = memory_ttl_s

    def execute(
        self, request: TaskRequest, is_cancelled: Callable[[], bool] | None = None
    ) -> TaskResult:
        cancelled = is_cancelled or (lambda: False)
        attempts = 0
        try:
            self._telemetry.emit(request, TaskState.RECEIVED, progress=0.05)
            if not request.natural_language_goal.strip():
                return self._telemetry.fail(request, ReasonCode.INVALID_GOAL, "goal is empty")

            target = self._parser.parse(request.natural_language_goal)
            recalled_zone: str | None = None
            if self._memory is not None and not target.location_hint:
                recalled = self._memory.recall(target, self._memory_ttl_s)
                if recalled is not None:
                    recalled_zone, _ = recalled
                    target = TargetSpec(
                        label=target.label,
                        attributes=target.attributes,
                        location_hint=recalled_zone,
                    )

            detail_suffix = f" (memory_hint={recalled_zone})" if recalled_zone else ""
            self._telemetry.emit(
                request, TaskState.PARSED, f"{target.label}{detail_suffix}", progress=0.12
            )

            candidates = tuple(self._planner.plan(target))
            if not candidates:
                return self._telemetry.fail(
                    request, ReasonCode.NO_CANDIDATES, "no search candidates"
                )
            self._telemetry.emit(
                request, TaskState.SEARCH_PLANNED, str(len(candidates)), progress=0.20
            )

            observations: list[TargetObservation] = []
            total = len(candidates)
            for idx, candidate in enumerate(candidates):
                if cancelled():
                    raise TaskCancelled()
                if self._telemetry.now >= request.deadline:
                    return self._telemetry.fail(request, ReasonCode.TIMEOUT, "deadline exceeded")

                base_progress = 0.20 + 0.70 * (idx / total)
                self._telemetry.emit(
                    request,
                    TaskState.NAVIGATING,
                    candidate.candidate_id,
                    progress=base_progress,
                    location=candidate.candidate_id,
                    attempts=attempts,
                )
                navigated = False
                for _ in range(self._max_navigation_attempts):
                    attempts += 1
                    if self._navigator.navigate(candidate, request.timeout_s):
                        navigated = True
                        break
                if not navigated:
                    self._telemetry.emit(
                        request,
                        TaskState.RECOVERING,
                        ReasonCode.NAVIGATION_FAILED.value,
                        progress=base_progress,
                        location=candidate.candidate_id,
                        attempts=attempts,
                    )
                    continue

                self._telemetry.emit(
                    request,
                    TaskState.OBSERVING,
                    candidate.candidate_id,
                    progress=base_progress + 0.35 / total,
                    location=candidate.candidate_id,
                    attempts=attempts,
                )
                found = tuple(self._vision.observe(target, request.timeout_s))
                observations.extend(found)
                verified = tuple(
                    item for item in found if item.confidence >= self._min_confidence
                )
                if verified:
                    if self._memory is not None:
                        self._memory.remember(candidate.candidate_id, verified[0])
                    self._telemetry.emit(
                        request,
                        TaskState.VERIFIED,
                        verified[0].observation_id,
                        progress=0.95,
                        location=candidate.candidate_id,
                        attempts=attempts,
                    )
                    self._telemetry.emit(
                        request,
                        TaskState.COMPLETE,
                        ReasonCode.SUCCESS.value,
                        progress=1.0,
                        location=candidate.candidate_id,
                        attempts=attempts,
                    )
                    detail = (
                        f"target verified (guided by memory: {recalled_zone})"
                        if recalled_zone
                        else "target verified"
                    )
                    return TaskResult(True, ReasonCode.SUCCESS, verified, detail)

            return self._telemetry.fail(
                request, ReasonCode.TARGET_NOT_FOUND, "search exhausted", observations
            )
        except TaskCancelled:
            return self._telemetry.fail(request, ReasonCode.CANCELLED, "task cancelled")
        except (ValueError, RuntimeError) as exc:
            return self._telemetry.fail(request, ReasonCode.INTERNAL_ERROR, str(exc))
