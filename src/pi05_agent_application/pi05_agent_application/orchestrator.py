from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from pi05_agent_core.domain import (
    AgentCapabilities,
    ReasonCode,
    SafetyPolicy,
    TargetObservation,
    TargetSpec,
    TaskEvent,
    TaskFeedback,
    TaskRequest,
    TaskResult,
    TaskState,
    TaskType,
)
from pi05_agent_core.ports import (
    EventSink,
    FeedbackSink,
    GoalParser,
    IntentClassifier,
    ManipulationPort,
    NavigationPort,
    SearchPlanner,
    VisionPort,
    WorldMemoryPort,
)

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
        self._events = events
        self._feedback = feedback
        self._safety = safety or SafetyPolicy()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._max_attempts = max_navigation_attempts

    def execute(
        self, request: TaskRequest, is_cancelled: Callable[[], bool] | None = None
    ) -> TaskResult:
        cancelled = is_cancelled or (lambda: False)
        self._emit(request, TaskState.RECEIVED, progress=0.05)
        if not self._safety.allow_navigation:
            return self._fail(
                request, ReasonCode.CAPABILITY_DISABLED, "navigation disabled by safety policy"
            )
        if not request.natural_language_goal.strip():
            return self._fail(request, ReasonCode.INVALID_GOAL, "goal is empty")

        spec = self._parser.parse(request.natural_language_goal)
        if not spec.location_hint:
            return self._fail(
                request, ReasonCode.INVALID_GOAL, "no destination room/zone specified"
            )
        self._emit(request, TaskState.PARSED, f"zone={spec.location_hint}", progress=0.20)

        candidates = tuple(self._planner.plan(spec))
        if not candidates:
            return self._fail(request, ReasonCode.NO_CANDIDATES, "no matching zone waypoint")

        # Planner prioritizes matching location_hint first
        target_wp = candidates[0]
        if cancelled():
            return self._fail(request, ReasonCode.CANCELLED, "task cancelled")
        if self._clock() >= request.deadline:
            return self._fail(request, ReasonCode.TIMEOUT, "deadline exceeded")

        self._emit(
            request,
            TaskState.NAVIGATING,
            target_wp.candidate_id,
            progress=0.45,
            location=target_wp.candidate_id,
        )
        for attempt in range(1, self._max_attempts + 1):
            if cancelled():
                return self._fail(request, ReasonCode.CANCELLED, "task cancelled")
            if self._navigator.navigate(target_wp, request.timeout_s):
                self._emit(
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
        return self._fail(
            request, ReasonCode.NAVIGATION_FAILED, f"failed to reach {target_wp.candidate_id}"
        )

    def _emit(
        self,
        request: TaskRequest,
        state: TaskState,
        detail: str = "",
        *,
        progress: float = 0.0,
        location: str = "",
        attempts: int = 0,
    ) -> None:
        self._events.append(TaskEvent(request.task_id, state, self._clock(), detail))
        if self._feedback is not None:
            self._feedback.publish(
                TaskFeedback(request.task_id, state, round(progress, 3), location, attempts, detail)
            )

    def _fail(self, request: TaskRequest, reason: ReasonCode, detail: str) -> TaskResult:
        state = TaskState.CANCELLED if reason is ReasonCode.CANCELLED else TaskState.FAILED
        self._emit(request, state, detail, progress=1.0)
        return TaskResult(False, reason, (), detail)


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
        self._events = events
        self._memory = memory
        self._feedback = feedback
        self._catalog = tuple(catalog)
        self._min_confidence = min_confidence
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def execute(
        self, request: TaskRequest, is_cancelled: Callable[[], bool] | None = None
    ) -> TaskResult:
        cancelled = is_cancelled or (lambda: False)
        try:
            self._emit(request, TaskState.RECEIVED, progress=0.05)
            spec = self._parser.parse(request.natural_language_goal)
            candidates = tuple(self._planner.plan(spec))
            if not candidates:
                return self._fail(request, ReasonCode.NO_CANDIDATES, "no inspection waypoints")

            # If user asked to inspect a single named room, inspect only that prioritized waypoint
            if spec.location_hint:
                candidates = candidates[:1]
            self._emit(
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
                if self._clock() >= request.deadline:
                    return self._fail(request, ReasonCode.TIMEOUT, "deadline exceeded", inventory)

                progress = 0.15 + 0.80 * (idx / total)
                self._emit(
                    request,
                    TaskState.NAVIGATING,
                    candidate.candidate_id,
                    progress=progress,
                    location=candidate.candidate_id,
                )
                if not self._navigator.navigate(candidate, request.timeout_s):
                    self._emit(
                        request,
                        TaskState.RECOVERING,
                        ReasonCode.NAVIGATION_FAILED.value,
                        progress=progress,
                        location=candidate.candidate_id,
                    )
                    continue

                self._emit(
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

            self._emit(
                request,
                TaskState.COMPLETE,
                f"cataloged {len(inventory)} objects",
                progress=1.0,
            )
            return TaskResult(
                True,
                ReasonCode.SUCCESS,
                tuple(inventory),
                f"scene inspection complete: {len(inventory)} objects recorded",
            )
        except TaskCancelled:
            return self._fail(request, ReasonCode.CANCELLED, "task cancelled")
        except (ValueError, RuntimeError) as exc:
            return self._fail(request, ReasonCode.INTERNAL_ERROR, str(exc))

    def _emit(
        self,
        request: TaskRequest,
        state: TaskState,
        detail: str = "",
        *,
        progress: float = 0.0,
        location: str = "",
    ) -> None:
        self._events.append(TaskEvent(request.task_id, state, self._clock(), detail))
        if self._feedback is not None:
            self._feedback.publish(
                TaskFeedback(request.task_id, state, round(progress, 3), location, 0, detail)
            )

    def _fail(
        self,
        request: TaskRequest,
        reason: ReasonCode,
        detail: str,
        observations: list[TargetObservation] | None = None,
    ) -> TaskResult:
        state = TaskState.CANCELLED if reason is ReasonCode.CANCELLED else TaskState.FAILED
        self._emit(request, state, detail, progress=1.0)
        return TaskResult(False, reason, tuple(observations or ()), detail)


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
        self._events = events
        self._feedback = feedback
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def execute(
        self, request: TaskRequest, is_cancelled: Callable[[], bool] | None = None
    ) -> TaskResult:
        if not self._safety.allow_manipulation:
            self._events.append(
                TaskEvent(
                    request.task_id,
                    TaskState.FAILED,
                    self._clock(),
                    "manipulation blocked by safety policy (allow_manipulation=false)",
                )
            )
            return TaskResult(
                False,
                ReasonCode.CAPABILITY_DISABLED,
                (),
                "manipulation disabled by safety policy",
            )
        if self._manipulation is None:
            self._events.append(
                TaskEvent(
                    request.task_id,
                    TaskState.FAILED,
                    self._clock(),
                    "no manipulation adapter configured",
                )
            )
            return TaskResult(
                False,
                ReasonCode.PROVIDER_UNAVAILABLE,
                (),
                "no manipulation adapter configured",
            )

        search_res = self._search.execute(request, is_cancelled=is_cancelled)
        if not search_res.success or not search_res.observations:
            return search_res

        target_obs = search_res.observations[0]
        self._events.append(
            TaskEvent(request.task_id, TaskState.MANIPULATING, self._clock(), target_obs.label)
        )
        if self._feedback is not None:
            self._feedback.publish(
                TaskFeedback(
                    request.task_id,
                    TaskState.MANIPULATING,
                    0.96,
                    detail=f"picking {target_obs.label}",
                )
            )
        picked = self._manipulation.pick(target_obs, request.timeout_s)
        if not picked:
            self._events.append(
                TaskEvent(
                    request.task_id,
                    TaskState.FAILED,
                    self._clock(),
                    f"manipulation failed for {target_obs.label}",
                )
            )
            return TaskResult(
                False,
                ReasonCode.INTERNAL_ERROR,
                search_res.observations,
                f"manipulation failed for {target_obs.label}",
            )

        self._events.append(
            TaskEvent(request.task_id, TaskState.COMPLETE, self._clock(), "object picked")
        )
        return TaskResult(
            True,
            ReasonCode.SUCCESS,
            search_res.observations,
            f"picked {target_obs.label} at ({target_obs.x:.2f}, {target_obs.y:.2f}, {target_obs.z:.2f})",
        )


class AgentOrchestrator:
    """Unified multi-task orchestrator providing intent routing, capabilities, and cancellation."""

    def __init__(
        self,
        *,
        intent_classifier: IntentClassifier,
        search_use_case: SearchObjectUseCase,
        navigate_use_case: NavigateToZoneUseCase,
        inspect_use_case: InspectSceneUseCase,
        pick_use_case: PickObjectUseCase,
        safety: SafetyPolicy | None = None,
        enabled_tools: Sequence[str] = (),
    ) -> None:
        self._classifier = intent_classifier
        self._search = search_use_case
        self._navigate = navigate_use_case
        self._inspect = inspect_use_case
        self._pick = pick_use_case
        self._safety = safety or SafetyPolicy()
        self._enabled_tools = tuple(enabled_tools)
        self._cancelled_tasks: set[str] = set()

    def get_capabilities(self) -> AgentCapabilities:
        """Report runtime capabilities and enabled tools (aligned with GetCapabilities.srv)."""
        caps = ["find_object", "inspect_scene"]
        if self._safety.allow_navigation:
            caps.append("navigate_to_zone")
        if self._safety.allow_manipulation:
            caps.append("pick_object")
        return AgentCapabilities(
            capabilities=tuple(caps),
            enabled_tools=self._enabled_tools,
            manipulation_allowed=self._safety.allow_manipulation,
        )

    def cancel_task(self, task_id: str) -> tuple[bool, str]:
        """Mark a task ID as cancelled (aligned with CancelTask.srv)."""
        cleaned = task_id.strip()
        if not cleaned:
            return False, "empty task_id"
        self._cancelled_tasks.add(cleaned)
        return True, f"cancel requested for {cleaned}"

    def execute(
        self,
        request: TaskRequest,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> TaskResult:
        """Classify intent (unless explicitly set) and execute the matching use case."""
        task_type = request.task_type or self._classifier.classify(request.natural_language_goal)

        def _check_cancelled() -> bool:
            return (request.task_id in self._cancelled_tasks) or (
                is_cancelled() if is_cancelled is not None else False
            )

        if task_type is TaskType.NAVIGATE_TO_ZONE:
            return self._navigate.execute(request, is_cancelled=_check_cancelled)
        if task_type is TaskType.INSPECT_SCENE:
            return self._inspect.execute(request, is_cancelled=_check_cancelled)
        if task_type is TaskType.PICK_OBJECT:
            return self._pick.execute(request, is_cancelled=_check_cancelled)
        return self._search.execute(request, is_cancelled=_check_cancelled)
