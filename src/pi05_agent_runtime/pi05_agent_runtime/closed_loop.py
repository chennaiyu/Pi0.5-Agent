from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pi05_agent_application.conformal_arbitrator import (
    ArbitrationDecision,
    ConformalArbitrator,
    FailureAttribution,
    NonconformitySignal,
    RecoveryAction,
)

from .async_executor import AsyncChunkExecutor, PhysicsSafetyFilter
from .client import RemoteRuntimeClient
from .protocol import (
    RecoveryDistillRequest,
    ResidualFeedbackRequest,
    VLAActionRequest,
    VLAActionResponse,
)


@dataclass(frozen=True)
class RecoveryOutcome:
    """Result returned by System 2 (Tabletop VLM-RUA) after handling a conformal interruption."""

    recovered: bool
    correction_delta: tuple[float, ...] | None = None
    correction_scale: tuple[float, ...] | None = None
    updated_instruction: str | None = None
    rollback_residual: bool = False
    tool_calls_used: int = 0
    feature: tuple[float, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class ClosedLoopEpisodeResult:
    """Full telemetry report from one end-to-end Dual-System closed-loop execution."""

    success: bool
    executed_steps: int
    interruptions: int
    recoveries_succeeded: int
    distilled_count: int
    rolled_back: bool
    total_stall_ms: float
    last_attribution: FailureAttribution
    last_recovery: RecoveryAction
    decisions: tuple[ArbitrationDecision, ...]
    final_instruction: str = ""
    rua_tool_calls: int = 0


class DualSystemClosedLoopController:
    """End-to-end closed-loop bridge unifying System 1 VLA, Conformal Arbitrator, and System 2 RUA.

    Execution lifecycle per skill sub-goal:
      1. Runs System 1 via ``AsyncChunkExecutor`` + ``PhysicsSafetyFilter`` (overlapped RPC).
      2. After every physical actuation step, samples 4-modality telemetry
         ``(visual_drift, action_variance, residual_3d, proprio_residual)`` and queries
         ``ConformalArbitrator.step()``.
      3. On conformal interrupt, halts System 1 mid-chunk, routes ``RecoveryAction`` to System 2,
         and:
         - If a residual adapter was active (``beta > 0``) when failure occurred, immediately sends
           negative feedback to ``POST /v1/vla/feedback`` (Safe Conformal Rollback).
         - If System 2 recovers with a verified action correction, pushes it to
           ``POST /v1/vla/distill`` so System 1 improves online without retraining the VLA.
      4. On clean completion with active residual (``beta > 0``), reinforces adapter trust.
    """

    def __init__(
        self,
        *,
        client: RemoteRuntimeClient,
        arbitrator: ConformalArbitrator,
        safety_filter: PhysicsSafetyFilter | None = None,
        prefetch_fraction: float = 0.5,
        max_recoveries: int = 2,
    ) -> None:
        self._client = client
        self._arbitrator = arbitrator
        self._executor = AsyncChunkExecutor(
            predict_fn=client.predict_vla_action,
            safety_filter=safety_filter or PhysicsSafetyFilter(),
            prefetch_fraction=prefetch_fraction,
        )
        self._max_recoveries = max(0, max_recoveries)

    def execute_subgoal(
        self,
        *,
        instruction: str,
        total_steps: int,
        build_request: Callable[[int], VLAActionRequest],
        apply_action: Callable[[tuple[float, ...]], None],
        measure_signal: Callable[[int, tuple[float, ...], VLAActionResponse], NonconformitySignal],
        on_recovery: Callable[[ArbitrationDecision, int], RecoveryOutcome] | None = None,
        is_done: Callable[[], bool] | None = None,
        context_embedding: tuple[float, ...] = (),
        mondrian_group: str | None = None,
        on_instruction_update: Callable[[str], None] | None = None,
    ) -> ClosedLoopEpisodeResult:
        """Run one sub-goal end-to-end with live conformal arbitration, RUA recovery, and distillation."""
        remaining_steps = max(1, total_steps)
        executed_total = 0
        interruptions = 0
        recoveries_succeeded = 0
        distilled_count = 0
        rolled_back = False
        total_stall_ms = 0.0
        rua_tool_calls = 0
        active_instruction = instruction
        decisions: list[ArbitrationDecision] = []
        last_attr = FailureAttribution.NONE
        last_rec = RecoveryAction.CONTINUE_SYSTEM1

        for attempt in range(self._max_recoveries + 1):
            self._arbitrator.reset_episode()
            trigger_decision: list[ArbitrationDecision] = []
            goal_reached = [False]
            step_offset = executed_total

            def _should_continue(
                local_step: int,
                safe_act: tuple[float, ...],
                resp: VLAActionResponse,
                *,
                _offset: int = step_offset,
                _triggers: list[ArbitrationDecision] = trigger_decision,
                _goal_reached: list[bool] = goal_reached,
            ) -> bool:
                if is_done is not None and is_done():
                    _goal_reached[0] = True
                    return False
                global_step = _offset + local_step
                sig = measure_signal(global_step, safe_act, resp)
                dec = self._arbitrator.step(sig, group=mondrian_group)
                decisions.append(dec)
                if dec.should_interrupt:
                    _triggers.append(dec)
                    return False
                return True

            def _build_step_request(
                local_i: int,
                *,
                _offset: int = step_offset,
            ) -> VLAActionRequest:
                return build_request(_offset + local_i)

            report = self._executor.run_rollout(
                total_steps=remaining_steps,
                build_request=_build_step_request,
                apply_action=apply_action,
                should_continue=_should_continue,
            )
            executed_total += report.executed_steps
            remaining_steps = max(0, total_steps - executed_total)
            total_stall_ms += report.total_stall_ms

            if goal_reached[0] or not report.interrupted:
                # Completed cleanly: reinforce residual trust if residual head contributed
                if report.max_residual_beta > 0.0:
                    self._client.report_residual_feedback(
                        ResidualFeedbackRequest(
                            context_key=active_instruction,
                            improved=True,
                            context_embedding=context_embedding,
                        )
                    )
                return ClosedLoopEpisodeResult(
                    success=report.executed_steps > 0,
                    executed_steps=executed_total,
                    interruptions=interruptions,
                    recoveries_succeeded=recoveries_succeeded,
                    distilled_count=distilled_count,
                    rolled_back=rolled_back,
                    total_stall_ms=round(total_stall_ms, 2),
                    last_attribution=last_attr,
                    last_recovery=last_rec,
                    decisions=tuple(decisions),
                    final_instruction=active_instruction,
                    rua_tool_calls=rua_tool_calls,
                )

            # Conformal interrupt occurred!
            interruptions += 1
            dec = trigger_decision[-1]
            last_attr = dec.attribution
            last_rec = dec.recommended_recovery

            # Safe Conformal Rollback: roll back immediately if no recovery handler can refine it,
            # or if recovery budget is exhausted while an active residual failed to prevent fault.
            if on_recovery is None:
                if report.max_residual_beta > 0.0:
                    self._client.report_residual_feedback(
                        ResidualFeedbackRequest(
                            context_key=active_instruction,
                            improved=False,
                            context_embedding=context_embedding,
                        )
                    )
                    rolled_back = True
                return ClosedLoopEpisodeResult(
                    success=False,
                    executed_steps=executed_total,
                    interruptions=interruptions,
                    recoveries_succeeded=recoveries_succeeded,
                    distilled_count=distilled_count,
                    rolled_back=rolled_back,
                    total_stall_ms=round(total_stall_ms, 2),
                    last_attribution=last_attr,
                    last_recovery=last_rec,
                    decisions=tuple(decisions),
                    final_instruction=active_instruction,
                    rua_tool_calls=rua_tool_calls,
                )

            if attempt >= self._max_recoveries:
                # Recovery budget exhausted: let System 1 finish remaining steps instead of hard abort
                if remaining_steps > 0:
                    tail_offset = executed_total

                    def _tail_req(
                        local_i: int,
                        *,
                        _offset: int = tail_offset,
                    ) -> VLAActionRequest:
                        return build_request(_offset + local_i)

                    def _tail_continue(
                        _local_step: int,
                        _safe_act: tuple[float, ...],
                        _resp: VLAActionResponse,
                    ) -> bool:
                        return not (is_done is not None and is_done())

                    tail = self._executor.run_rollout(
                        total_steps=remaining_steps,
                        build_request=_tail_req,
                        apply_action=apply_action,
                        should_continue=_tail_continue,
                    )
                    executed_total += tail.executed_steps
                    total_stall_ms += tail.total_stall_ms
                done_ok = bool(is_done is not None and is_done())
                if not done_ok and report.max_residual_beta > 0.0:
                    self._client.report_residual_feedback(
                        ResidualFeedbackRequest(
                            context_key=active_instruction,
                            improved=False,
                            context_embedding=context_embedding,
                        )
                    )
                    rolled_back = True
                return ClosedLoopEpisodeResult(
                    success=done_ok,
                    executed_steps=executed_total,
                    interruptions=interruptions,
                    recoveries_succeeded=recoveries_succeeded,
                    distilled_count=distilled_count,
                    rolled_back=rolled_back,
                    total_stall_ms=round(total_stall_ms, 2),
                    last_attribution=last_attr,
                    last_recovery=last_rec,
                    decisions=tuple(decisions),
                    final_instruction=active_instruction,
                    rua_tool_calls=rua_tool_calls,
                )

            rec_outcome = on_recovery(dec, executed_total)
            rua_tool_calls += max(0, rec_outcome.tool_calls_used)
            if rec_outcome.rollback_residual:
                self._client.report_residual_feedback(
                    ResidualFeedbackRequest(
                        context_key=active_instruction,
                        improved=False,
                        context_embedding=context_embedding,
                    )
                )
                rolled_back = True

            if rec_outcome.updated_instruction:
                cleaned = rec_outcome.updated_instruction.strip()
                if cleaned:
                    active_instruction = cleaned
                    if on_instruction_update is not None:
                        on_instruction_update(active_instruction)

            if not rec_outcome.recovered:
                if report.max_residual_beta > 0.0 and not rec_outcome.rollback_residual:
                    self._client.report_residual_feedback(
                        ResidualFeedbackRequest(
                            context_key=active_instruction,
                            improved=False,
                            context_embedding=context_embedding,
                        )
                    )
                    rolled_back = True
                return ClosedLoopEpisodeResult(
                    success=False,
                    executed_steps=executed_total,
                    interruptions=interruptions,
                    recoveries_succeeded=recoveries_succeeded,
                    distilled_count=distilled_count,
                    rolled_back=rolled_back,
                    total_stall_ms=round(total_stall_ms, 2),
                    last_attribution=last_attr,
                    last_recovery=last_rec,
                    decisions=tuple(decisions),
                    final_instruction=active_instruction,
                    rua_tool_calls=rua_tool_calls,
                )

            recoveries_succeeded += 1
            if rec_outcome.correction_delta is not None or rec_outcome.correction_scale is not None:
                delta_payload = rec_outcome.correction_delta or (0.0,) * 7
                scale_payload = rec_outcome.correction_scale or ()
                distill_resp = self._client.distill_recovery(
                    RecoveryDistillRequest(
                        context_key=active_instruction,
                        feature=rec_outcome.feature,
                        action_delta=delta_payload,
                        context_embedding=context_embedding,
                        action_scale=scale_payload,
                    )
                )
                if distill_resp is not None and distill_resp.get("ok"):
                    distilled_count += 1

            if remaining_steps == 0:
                remaining_steps = 1

        return ClosedLoopEpisodeResult(
            success=False,
            executed_steps=executed_total,
            interruptions=interruptions,
            recoveries_succeeded=recoveries_succeeded,
            distilled_count=distilled_count,
            rolled_back=rolled_back,
            total_stall_ms=round(total_stall_ms, 2),
            last_attribution=last_attr,
            last_recovery=last_rec,
            decisions=tuple(decisions),
            final_instruction=active_instruction,
            rua_tool_calls=rua_tool_calls,
        )
