from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

from .protocol import VLAActionRequest, VLAActionResponse


class PhysicsSafetyFilter:
    """Sub-millisecond kinematic/jerk safety shield inspired by ActionGround.

    Enforces per-step translational/rotational velocity bounds and smooths abrupt acceleration
    jumps between consecutive actions without modifying frozen VLA weights.
    """

    def __init__(
        self,
        *,
        max_delta_pos: float = 0.08,
        max_delta_rot: float = 0.25,
        max_accel: float = 0.05,
        smoothing_alpha: float = 0.65,
        gripper_bounds: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        self._max_pos = max_delta_pos
        self._max_rot = max_delta_rot
        self._max_accel = max_accel
        self._smoothing_alpha = smoothing_alpha
        self._gripper_min, self._gripper_max = gripper_bounds
        self._prev_action: tuple[float, ...] | None = None

    def reset(self) -> None:
        self._prev_action = None

    def filter_action(self, raw_action: Sequence[float]) -> tuple[float, ...]:
        """Clamp velocity & acceleration jumps and return physically safe smoothed action."""
        vals = [float(x) for x in raw_action]
        if len(vals) < 6:
            out = tuple(round(v, 5) for v in vals)
            self._prev_action = out
            return out

        # 1. Bound translational displacement norm (dims 0..2)
        pos_norm = math.sqrt(vals[0] ** 2 + vals[1] ** 2 + vals[2] ** 2)
        if pos_norm > self._max_pos and pos_norm > 1e-9:
            scale = self._max_pos / pos_norm
            vals[0] *= scale
            vals[1] *= scale
            vals[2] *= scale

        # 2. Bound rotational displacement norm (dims 3..5)
        rot_norm = math.sqrt(vals[3] ** 2 + vals[4] ** 2 + vals[5] ** 2)
        if rot_norm > self._max_rot and rot_norm > 1e-9:
            scale = self._max_rot / rot_norm
            vals[3] *= scale
            vals[4] *= scale
            vals[5] *= scale

        # 3. Exponential smoothing + acceleration clamping against previous step
        if self._prev_action is not None and len(self._prev_action) == len(vals):
            alpha = self._smoothing_alpha
            for idx in range(6):
                blended = alpha * vals[idx] + (1.0 - alpha) * self._prev_action[idx]
                delta = blended - self._prev_action[idx]
                if abs(delta) > self._max_accel:
                    blended = self._prev_action[idx] + math.copysign(self._max_accel, delta)
                vals[idx] = blended

        # Keep gripper slot (index 6+) within configured bounds ([0, 1] or [-1, 1] for LIBERO)
        for idx in range(6, len(vals)):
            vals[idx] = max(self._gripper_min, min(self._gripper_max, vals[idx]))

        safe = tuple(round(v, 5) for v in vals)
        self._prev_action = safe
        return safe


@dataclass(frozen=True)
class AsyncExecutionReport:
    """Telemetry summarizing latency hiding, conformal interruption, and safety filtering."""

    executed_steps: int
    rpc_calls: int
    total_stall_ms: float
    avg_stall_ms_per_rpc: float
    actions: tuple[tuple[float, ...], ...]
    interrupted: bool = False
    max_residual_beta: float = 0.0


class AsyncChunkExecutor:
    """Overlaps remote VLA inference with robot actuation + temporal ensembling (VLALagBench fix).

    Prefetches the next action chunk in a background worker once execution passes
    ``prefetch_step`` inside the current chunk, then blends overlapping actions smoothly.
    """

    def __init__(
        self,
        *,
        predict_fn: Callable[[VLAActionRequest], VLAActionResponse],
        safety_filter: PhysicsSafetyFilter | None = None,
        prefetch_fraction: float = 0.5,
        ensemble_weight: float = 0.5,
    ) -> None:
        self._predict_fn = predict_fn
        self._filter = safety_filter or PhysicsSafetyFilter()
        self._prefetch_fraction = max(0.1, min(0.9, prefetch_fraction))
        self._ensemble_weight = max(0.0, min(1.0, ensemble_weight))

    def run_rollout(
        self,
        *,
        total_steps: int,
        build_request: Callable[[int], VLAActionRequest],
        apply_action: Callable[[tuple[float, ...]], None],
        should_continue: Callable[[int, tuple[float, ...], VLAActionResponse], bool] | None = None,
    ) -> AsyncExecutionReport:
        """Execute total_steps with overlapped background prefetch, safety shield, and live gating."""
        self._filter.reset()
        executed: list[tuple[float, ...]] = []
        rpc_calls = 0
        total_stall_ms = 0.0
        interrupted = False
        max_beta = 0.0

        with ThreadPoolExecutor(max_workers=1) as pool:
            t0 = time.perf_counter()
            current_resp = self._predict_fn(build_request(0))
            total_stall_ms += (time.perf_counter() - t0) * 1000.0
            rpc_calls += 1
            if not current_resp.ok or not current_resp.action_chunk:
                return AsyncExecutionReport(
                    0, rpc_calls, round(total_stall_ms, 2), round(total_stall_ms, 2), ()
                )

            max_beta = max(max_beta, float(current_resp.metadata.get("residual_beta", 0.0)))
            current_chunk = list(current_resp.action_chunk)
            chunk_idx = 0
            pending_future: Future[VLAActionResponse] | None = None

            for step_i in range(total_steps):
                horizon = len(current_chunk)
                prefetch_trigger = max(1, int(horizon * self._prefetch_fraction))

                if (
                    pending_future is None
                    and chunk_idx >= prefetch_trigger
                    and (step_i + (horizon - chunk_idx)) < total_steps
                ):
                    pending_future = pool.submit(self._predict_fn, build_request(step_i))

                raw_act = current_chunk[chunk_idx]

                # Boundary-preserving temporal ensembling: wait until chunk finishes so horizon
                # is preserved, blend only continuous motion dims (0..5), never average gripper.
                if (
                    chunk_idx == len(current_chunk) - 1
                    and pending_future is not None
                    and pending_future.done()
                ):
                    next_resp = pending_future.result()
                    rpc_calls += 1
                    pending_future = None
                    if next_resp.ok and next_resp.action_chunk:
                        w = self._ensemble_weight
                        nxt0 = next_resp.action_chunk[0]
                        dim = min(len(raw_act), len(nxt0))
                        raw_act = tuple(
                            (w * float(nxt0[j]) + (1.0 - w) * float(raw_act[j]))
                            if j < 6
                            else float(raw_act[j])
                            for j in range(dim)
                        )
                        current_resp = next_resp
                        max_beta = max(
                            max_beta, float(current_resp.metadata.get("residual_beta", 0.0))
                        )
                        current_chunk = list(next_resp.action_chunk)
                        chunk_idx = 0

                safe_act = self._filter.filter_action(raw_act)
                apply_action(safe_act)
                executed.append(safe_act)
                chunk_idx += 1

                if should_continue is not None and not should_continue(step_i, safe_act, current_resp):
                    interrupted = True
                    if pending_future is not None:
                        pending_future.cancel()
                    break

                if chunk_idx >= len(current_chunk) and step_i + 1 < total_steps:
                    t_wait = time.perf_counter()
                    if pending_future is not None:
                        next_resp = pending_future.result()
                        pending_future = None
                    else:
                        next_resp = self._predict_fn(build_request(step_i + 1))
                    total_stall_ms += (time.perf_counter() - t_wait) * 1000.0
                    rpc_calls += 1
                    if not next_resp.ok or not next_resp.action_chunk:
                        break
                    current_resp = next_resp
                    max_beta = max(max_beta, float(current_resp.metadata.get("residual_beta", 0.0)))
                    current_chunk = list(next_resp.action_chunk)
                    chunk_idx = 0

        avg_stall = total_stall_ms / max(1, rpc_calls)
        return AsyncExecutionReport(
            executed_steps=len(executed),
            rpc_calls=rpc_calls,
            total_stall_ms=round(total_stall_ms, 2),
            avg_stall_ms_per_rpc=round(avg_stall, 2),
            actions=tuple(executed),
            interrupted=interrupted,
            max_residual_beta=round(max_beta, 4),
        )
