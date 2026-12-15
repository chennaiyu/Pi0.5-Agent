from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import ClassVar

from pi05_agent_core.domain import (
    AgentStep,
    ReasonCode,
    RUARunMetrics,
    RUARunResult,
    TaskRequest,
    TaskResult,
    TaskState,
)
from pi05_agent_core.ports import EventSink, FeedbackSink, RUAPolicyPort

from ._telemetry import TaskTelemetryEmitter
from .rua_tools import RobotToolRegistry


@dataclass
class _EpisodeStats:
    """Mutable telemetry accumulator for a single RUA episode."""

    started_at: float = field(default_factory=time.perf_counter)
    policy_calls: int = 0
    tool_calls: int = 0
    memory_hits: int = 0
    memory_invalidations: int = 0
    recoveries: int = 0

    def to_metrics(self, total_steps: int) -> RUARunMetrics:
        return RUARunMetrics(
            total_steps=total_steps,
            tool_calls=self.tool_calls,
            policy_calls=self.policy_calls,
            total_latency_ms=round((time.perf_counter() - self.started_at) * 1000.0, 2),
            memory_hits=self.memory_hits,
            memory_invalidations=self.memory_invalidations,
            recoveries=self.recoveries,
        )


class RUAAgentRunner:
    """Bounded, auditable ReAct execution loop with safety gating and quantitative metrics."""

    _TOOL_STATE_MAP: ClassVar[dict[str, TaskState]] = {
        "nav_goto": TaskState.NAVIGATING,
        "vision_scan": TaskState.OBSERVING,
        "manip_pick": TaskState.MANIPULATING,
        "execute_skill": TaskState.MANIPULATING,
        "list_zones": TaskState.SEARCH_PLANNED,
        "scene_summary": TaskState.PARSED,
        "memory_query": TaskState.PARSED,
        "memory_invalidate": TaskState.RECOVERING,
    }

    def __init__(
        self,
        *,
        registry: RobotToolRegistry,
        policy: RUAPolicyPort,
        events: EventSink,
        feedback: FeedbackSink | None = None,
        max_steps: int = 24,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self._registry = registry
        self._policy = policy
        self._telemetry = TaskTelemetryEmitter(events, feedback, clock)
        self._max_steps = max_steps

    def run(
        self,
        request: TaskRequest,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> RUARunResult:
        cancelled = is_cancelled or (lambda: False)
        stats = _EpisodeStats()
        trace: list[AgentStep] = []

        self._telemetry.emit(
            request, TaskState.RECEIVED, request.natural_language_goal, progress=0.05
        )
        capabilities = self._registry.get_capabilities()

        for step_idx in range(1, self._max_steps + 1):
            if cancelled():
                return self._finish(request, trace, stats, False, ReasonCode.CANCELLED, "task cancelled")
            if self._telemetry.now >= request.deadline:
                return self._finish(request, trace, stats, False, ReasonCode.TIMEOUT, "deadline exceeded")

            stats.policy_calls += 1
            decision = self._policy.decide(
                goal=request.natural_language_goal,
                tool_specs=self._registry.tool_specs,
                trace=trace,
                capabilities=capabilities,
            )

            if decision.finish or decision.tool_call is None:
                trace.append(AgentStep(step_index=step_idx, thought=decision.thought))
                return self._finish(
                    request,
                    trace,
                    stats,
                    decision.success,
                    decision.reason,
                    decision.detail or decision.thought,
                )

            call = decision.tool_call
            stats.tool_calls += 1
            remaining_s = max(1.0, (request.deadline - self._telemetry.now).total_seconds())
            progress = min(0.95, 0.10 + 0.85 * (step_idx / self._max_steps))
            self._telemetry.emit(
                request,
                self._TOOL_STATE_MAP.get(call.name, TaskState.OBSERVING),
                f"{call.name}({dict(call.arguments)})",
                progress=progress,
                location=self._registry.current_location,
                attempts=stats.tool_calls,
            )

            result = self._registry.execute(call, timeout_s=remaining_s)
            trace.append(
                AgentStep(
                    step_index=step_idx,
                    thought=decision.thought,
                    tool_call=call,
                    tool_result=result,
                )
            )

            if call.name == "memory_query" and result.success and result.output.get("found"):
                stats.memory_hits += 1
            elif call.name == "memory_invalidate" and result.success:
                stats.memory_invalidations += 1
                stats.recoveries += 1
                self._telemetry.emit(
                    request,
                    TaskState.RECOVERING,
                    f"invalidated stale memory at {call.arguments.get('zone', '')}",
                    progress=progress,
                    location=self._registry.current_location,
                    attempts=stats.tool_calls,
                )
            elif not result.success:
                stats.recoveries += 1
                if result.output.get("reason_code") == ReasonCode.CAPABILITY_DISABLED.value:
                    return self._finish(
                        request, trace, stats, False, ReasonCode.CAPABILITY_DISABLED, result.error
                    )

        return self._finish(
            request, trace, stats, False, ReasonCode.TIMEOUT, f"max_steps ({self._max_steps}) reached"
        )

    def _finish(
        self,
        request: TaskRequest,
        trace: list[AgentStep],
        stats: _EpisodeStats,
        success: bool,
        reason: ReasonCode,
        detail: str,
    ) -> RUARunResult:
        state = (
            TaskState.COMPLETE
            if success
            else (TaskState.CANCELLED if reason is ReasonCode.CANCELLED else TaskState.FAILED)
        )
        self._telemetry.emit(
            request,
            state,
            detail,
            progress=1.0,
            location=self._registry.current_location,
            attempts=stats.tool_calls,
        )
        task_result = TaskResult(
            success=success,
            reason=reason,
            observations=self._registry.verified_observations,
            detail=detail,
        )
        return RUARunResult(
            task_result=task_result,
            trace=tuple(trace),
            metrics=stats.to_metrics(len(trace)),
        )
