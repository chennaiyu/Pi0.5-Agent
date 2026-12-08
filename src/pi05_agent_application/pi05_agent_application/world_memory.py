from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from pi05_agent_core.domain import TargetObservation, TargetSpec


class InMemoryWorldModel:
    """In-memory spatial memory storing verified objects by zone with TTL expiration."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        # Keyed by (zone, label, color) so re-observing updates the latest 3D pose cleanly
        self._entries: dict[tuple[str, str, str], TargetObservation] = {}

    def remember(self, zone: str, observation: TargetObservation) -> None:
        color = observation.attributes.get("color", "").lower()
        key = (zone.strip().lower(), observation.label.strip().lower(), color)
        self._entries[key] = observation

    def recall(
        self, target: TargetSpec, max_age_s: float
    ) -> tuple[str, TargetObservation] | None:
        now = self._clock()
        want_label = target.label.strip().lower()
        want_color = target.attributes.get("color", "").strip().lower()

        best: tuple[str, TargetObservation] | None = None
        for (zone, label, color), obs in self._entries.items():
            if label != want_label:
                continue
            if want_color and color and color != want_color:
                continue
            age_s = (now - obs.source_timestamp).total_seconds()
            if age_s > max_age_s:
                continue
            if best is None or obs.source_timestamp > best[1].source_timestamp:
                best = (zone, obs)
        return best

    def snapshot(self) -> Sequence[tuple[str, TargetObservation]]:
        return tuple((zone, obs) for (zone, _, _), obs in self._entries.items())
