from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime

from pi05_agent_core.domain import (
    ReasonCode,
    SafetyPolicy,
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
    ManipulationPort,
    NavigationPort,
    SearchPlanner,
    VisionPort,
    WorldMemoryPort,
)

from ._telemetry import TaskTelemetryEmitter
from .search_object import SearchObjectUseCase, TaskCancelled

DEFAULT_INSPECT_CATALOG: tuple[TargetSpec, ...] = (
    TargetSpec(label="cup", attributes={"color": "red"}),
    TargetSpec(label="bottle", attributes={"color": "blue"}),
    TargetSpec(label="apple", attributes={"color": "green"}),
    TargetSpec(label="box", attributes={"color": "yellow"}),
    TargetSpec(label="book", attributes={"color": "red"}),
)


class NavigateToZoneUseCase:
    """Navigates the robot to a requested room/zone without performing visual search."""

    def __init__(
        self,
        parser: GoalParser,
        planner: SearchPlanner,
        navigator: NavigationPort,
        events: EventSink,
        *,
        feedback: FeedbackSink | None = None,
        safety: SafetyPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
        max_navigation_attempts: int = 2,
    ) -> None:
        self._parser = parser
        self._planner = planner
        self._navigator = navigator
        self._telemetry = TaskTelemetryEmitter(events, feedback, clock)
        self._safety = safety or SafetyPolicy()
        self._max_attempts = max_navigation_attempts

    def execute(
        self, request: TaskRequest, is_cancelled: Callable[[], bool] | None = None
    ) -> TaskResult:
        cancelled = is_cancelled or (lambda: False)
        self._telemetry.emit(request, TaskState.RECEIVED, progress=0.05)
        if not self._safety.allow_navigation:
            return self._telemetry.fail(
                request, ReasonCode.CAPABILITY_DISABLED, "navigation disabled by safety policy"
            )
        if not request.natural_language_goal.strip():
            return self._telemetry.fail(request, ReasonCode.INVALID_GOAL, "goal is empty")

        spec = self._parser.parse(request.natural_language_goal)
        if not spec.location_hint:
            return self._telemetry.fail(
                request, ReasonCode.INVALID_GOAL, "no destination room/zone specified"
            )
        self._telemetry.emit(request, TaskState.PARSED, f"zone={spec.location_hint}", progress=0.20)

        candidates = tuple(self._planner.plan(spec))
        if not candidates:
            return self._telemetry.fail(
                request, ReasonCode.NO_CANDIDATES, "no matching zone waypoint"
            )

        target_wp = candidates[0]
        if cancelled():
            return self._telemetry.fail(request, ReasonCode.CANCELLED, "task cancelled")
        if self._telemetry.now >= request.deadline:
            return self._telemetry.fail(request, ReasonCode.TIMEOUT, "deadline exceeded")

        self._telemetry.emit(
            request,
            TaskState.NAVIGATING,
            target_wp.candidate_id,
            progress=0.45,
            location=target_wp.candidate_id,
        )
        for attempt in range(1, self._max_attempts + 1):
            if cancelled():
                return self._telemetry.fail(request, ReasonCode.CANCELLED, "task cancelled")
            if self._navigator.navigate(target_wp, request.timeout_s):
                self._telemetry.emit(
                    request,
                    TaskState.COMPLETE,
                    f"arrived at {target_wp.candidate_id}",
                    progress=1.0,
                    location=target_wp.candidate_id,
                    attempts=attempt,
                )
                return TaskResult(
                    True, ReasonCode.SUCCESS, (), f"arrived at {target_wp.candidate_id}"
                )
        return self._telemetry.fail(
            request, ReasonCode.NAVIGATION_FAILED, f"failed to reach {target_wp.candidate_id}"
        )


class InspectSceneUseCase:
    """Patrols rooms to build a verified inventory of objects and populate WorldMemoryPort."""

    def __init__(
        self,
        parser: GoalParser,
        planner: SearchPlanner,
        navigator: NavigationPort,
        vision: VisionPort,
        events: EventSink,
        *,
        memory: WorldMemoryPort | None = None,
        feedback: FeedbackSink | None = None,
        catalog: Sequence[TargetSpec] = DEFAULT_INSPECT_CATALOG,
        min_confidence: float = 0.75,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._parser = parser
        self._planner = planner
        self._navigator = navigator
        self._vision = vision
        self._telemetry = TaskTelemetryEmitter(events, feedback, clock)
        self._memory = memory
        self._catalog = tuple(catalog)
        self._min_confidence = min_confidence

    def execute(
        self, request: TaskRequest, is_cancelled: Callable[[], bool] | None = None
    ) -> TaskResult:
        cancelled = is_cancelled or (lambda: False)
        try:
            self._telemetry.emit(request, TaskState.RECEIVED, progress=0.05)
            spec = self._parser.parse(request.natural_language_goal)
            candidates = tuple(self._planner.plan(spec))
            if not candidates:
                return self._telemetry.fail(
                    request, ReasonCode.NO_CANDIDATES, "no inspection waypoints"
                )

            if spec.location_hint:
                candidates = candidates[:1]
            self._telemetry.emit(
                request,
                TaskState.SEARCH_PLANNED,
                f"inspect_waypoints={len(candidates)}",
                progress=0.15,
            )

            inventory: list[TargetObservation] = []
            total = len(candidates)
            for idx, candidate in enumerate(candidates):
                if cancelled():
                    raise TaskCancelled()
                if self._telemetry.now >= request.deadline:
                    return self._telemetry.fail(
                        request, ReasonCode.TIMEOUT, "deadline exceeded", inventory
                    )

                progress = 0.15 + 0.80 * (idx / total)
                self._telemetry.emit(
                    request,
                    TaskState.NAVIGATING,
                    candidate.candidate_id,
                    progress=progress,
                    location=candidate.candidate_id,
                )
                if not self._navigator.navigate(candidate, request.timeout_s):
                    self._telemetry.emit(
                        request,
                        TaskState.RECOVERING,
                        ReasonCode.NAVIGATION_FAILED.value,
                        progress=progress,
                        location=candidate.candidate_id,
                    )
                    continue

                self._telemetry.emit(
                    request,
                    TaskState.OBSERVING,
                    candidate.candidate_id,
                    progress=progress + 0.40 / total,
                    location=candidate.candidate_id,
                )
                for item_spec in self._catalog:
                    if cancelled():
                        raise TaskCancelled()
                    found = self._vision.observe(item_spec, request.timeout_s)
                    verified = [obs for obs in found if obs.confidence >= self._min_confidence]
                    if verified:
                        best = max(verified, key=lambda o: o.confidence)
                        attrs = dict(best.attributes)
                        attrs["zone"] = candidate.candidate_id
                        tagged = TargetObservation(
                            observation_id=best.observation_id,
                            label=best.label,
                            confidence=best.confidence,
                            frame_id=best.frame_id,
                            x=best.x,
                            y=best.y,
                            z=best.z,
                            source_timestamp=best.source_timestamp,
                            attributes=attrs,
                        )
                        inventory.append(tagged)
                        if self._memory is not None:
                            self._memory.remember(candidate.candidate_id, tagged)

            self._telemetry.emit(
                request, TaskState.COMPLETE, f"cataloged {len(inventory)} objects", progress=1.0
            )
            return TaskResult(
                True,
                ReasonCode.SUCCESS,
                tuple(inventory),
                f"scene inspection complete: {len(inventory)} objects recorded",
            )
        except TaskCancelled:
            return self._telemetry.fail(request, ReasonCode.CANCELLED, "task cancelled")
        except (ValueError, RuntimeError) as exc:
            return self._telemetry.fail(request, ReasonCode.INTERNAL_ERROR, str(exc))


class PickObjectUseCase:
    """Safety-gated find-and-pick use case (Phase 2 seam for manipulation / pi0.5 policy)."""

    def __init__(
        self,
        search_use_case: SearchObjectUseCase,
        manipulation: ManipulationPort | None,
        safety: SafetyPolicy,
        events: EventSink,
        *,
        feedback: FeedbackSink | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._search = search_use_case
        self._manipulation = manipulation
        self._safety = safety
        self._telemetry = TaskTelemetryEmitter(events, feedback, clock)

    def execute(
        self, request: TaskRequest, is_cancelled: Callable[[], bool] | None = None
    ) -> TaskResult:
        if not self._safety.allow_manipulation:
            return self._telemetry.fail(
                request, ReasonCode.CAPABILITY_DISABLED, "manipulation disabled by safety policy"
            )
        if self._manipulation is None:
            return self._telemetry.fail(
                request, ReasonCode.PROVIDER_UNAVAILABLE, "no manipulation adapter configured"
            )

        search_res = self._search.execute(request, is_cancelled=is_cancelled)
        if not search_res.success or not search_res.observations:
            return search_res

        target_obs = search_res.observations[0]
        self._telemetry.emit(
            request,
            TaskState.MANIPULATING,
            f"picking {target_obs.label}",
            progress=0.96,
        )
        if not self._manipulation.pick(target_obs, request.timeout_s):
            return self._telemetry.fail(
                request,
                ReasonCode.INTERNAL_ERROR,
                f"manipulation failed for {target_obs.label}",
                list(search_res.observations),
            )

        self._telemetry.emit(request, TaskState.COMPLETE, "object picked", progress=1.0)
        return TaskResult(
            True,
            ReasonCode.SUCCESS,
            search_res.observations,
            f"picked {target_obs.label} at ({target_obs.x:.2f}, {target_obs.y:.2f}, {target_obs.z:.2f})",
        )
