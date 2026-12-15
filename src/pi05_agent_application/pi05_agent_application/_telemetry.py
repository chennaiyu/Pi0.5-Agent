from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from pi05_agent_core.domain import (
    ReasonCode,
    TargetObservation,
    TaskEvent,
    TaskFeedback,
    TaskRequest,
    TaskResult,
    TaskState,
)
from pi05_agent_core.ports import EventSink, FeedbackSink


class TaskTelemetryEmitter:
    """Shared helper emitting paired TaskEvent audit entries and TaskFeedback progress updates."""

    def __init__(
        self,
        events: EventSink,
        feedback: FeedbackSink | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._events = events
        self._feedback = feedback
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    @property
    def now(self) -> datetime:
        return self._clock()

    def emit(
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
                TaskFeedback(
                    task_id=request.task_id,
                    state=state,
                    progress=round(progress, 3),
                    current_location=location,
                    attempts=attempts,
                    detail=detail,
                )
            )

    def fail(
        self,
        request: TaskRequest,
        reason: ReasonCode,
        detail: str,
        observations: list[TargetObservation] | None = None,
    ) -> TaskResult:
        state = TaskState.CANCELLED if reason is ReasonCode.CANCELLED else TaskState.FAILED
        self.emit(request, state, detail, progress=1.0)
        return TaskResult(False, reason, tuple(observations or ()), detail)
