from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from pi05_agent_core.domain import TargetObservation

from .color_vision import BoundingBox, FrameDetection


@dataclass(frozen=True)
class VerificationDecision:
    """Outcome of multi-frame temporal and spatial consistency checking."""

    verified: bool
    confirmed_frames: int
    required_frames: int
    observation: TargetObservation | None = None
    bbox: BoundingBox | None = None
    reason: str = ""


class TemporalConsistencyVerifier:
    """Requires multiple fresh, spatially consistent detections before verifying a target."""

    def __init__(
        self,
        *,
        min_consistent_frames: int = 2,
        min_confidence: float = 0.75,
        max_position_drift_m: float = 0.25,
        max_frame_age_s: float = 5.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if min_consistent_frames <= 0:
            raise ValueError("min_consistent_frames must be positive")
        self._min_frames = min_consistent_frames
        self._min_confidence = min_confidence
        self._max_drift_m = max_position_drift_m
        self._max_frame_age_s = max_frame_age_s
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._history: list[FrameDetection] = []

    def reset(self) -> None:
        """Clear accumulated observations when moving to a new viewpoint."""
        self._history.clear()

    @property
    def required_frames(self) -> int:
        return self._min_frames

    def update(self, detections: list[FrameDetection]) -> VerificationDecision:
        """Ingest detections from one camera frame and check spatio-temporal consistency."""
        now = self._clock()
        best = self._select_best_candidate(detections, now)
        if best is None:
            return VerificationDecision(
                verified=False,
                confirmed_frames=len(self._history),
                required_frames=self._min_frames,
                reason="no_valid_candidate",
            )

        # Keep only fresh history entries close to the latest 3D position
        consistent: list[FrameDetection] = []
        for prev in self._history:
            age_s = (now - prev.observation.source_timestamp).total_seconds()
            if age_s > self._max_frame_age_s:
                continue
            if prev.observation.frame_id != best.observation.frame_id:
                continue
            if self._distance_3d(prev.observation, best.observation) <= self._max_drift_m:
                consistent.append(prev)

        consistent.append(best)
        self._history = consistent

        if len(consistent) < self._min_frames:
            return VerificationDecision(
                verified=False,
                confirmed_frames=len(consistent),
                required_frames=self._min_frames,
                observation=best.observation,
                bbox=best.bbox,
                reason="awaiting_confirmation",
            )

        # Average 3D position and confidence over consistent frames for stability
        avg_x = sum(item.observation.x for item in consistent) / len(consistent)
        avg_y = sum(item.observation.y for item in consistent) / len(consistent)
        avg_z = sum(item.observation.z for item in consistent) / len(consistent)
        avg_conf = sum(item.observation.confidence for item in consistent) / len(consistent)
        latest = best.observation
        attrs = dict(latest.attributes)
        attrs["confirmed_frames"] = str(len(consistent))

        fused = TargetObservation(
            observation_id=latest.observation_id,
            label=latest.label,
            confidence=round(avg_conf, 3),
            frame_id=latest.frame_id,
            x=round(avg_x, 3),
            y=round(avg_y, 3),
            z=round(avg_z, 3),
            source_timestamp=latest.source_timestamp,
            attributes=attrs,
        )
        return VerificationDecision(
            verified=True,
            confirmed_frames=len(consistent),
            required_frames=self._min_frames,
            observation=fused,
            bbox=best.bbox,
            reason="verified",
        )

    def _select_best_candidate(
        self, detections: list[FrameDetection], now: datetime
    ) -> FrameDetection | None:
        eligible: list[FrameDetection] = []
        for det in detections:
            if not det.accepted:
                continue
            if det.observation.confidence < self._min_confidence:
                continue
            age_s = (now - det.observation.source_timestamp).total_seconds()
            if age_s > self._max_frame_age_s:
                continue
            eligible.append(det)
        if not eligible:
            return None
        return max(eligible, key=lambda item: item.observation.confidence)

    @staticmethod
    def _distance_3d(a: TargetObservation, b: TargetObservation) -> float:
        return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
