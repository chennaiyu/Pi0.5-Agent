from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from pi05_agent_core.domain import TargetObservation, TargetSpec


class InMemoryWorldModel:
    """Dynamic spatial memory storing verified objects by zone with TTL and invalidation."""

    def __init__(
        self,
        clock: Callable[[], datetime] | None = None,
        *,
        decay_half_life_s: float = 300.0,
    ) -> None:
        if decay_half_life_s <= 0.0:
            raise ValueError("decay_half_life_s must be positive")
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._decay_half_life_s = decay_half_life_s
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
        best_score = -1.0
        for (zone, label, color), obs in self._entries.items():
            if label != want_label:
                continue
            if want_color and color and color != want_color:
                continue
            age_s = max(0.0, (now - obs.source_timestamp).total_seconds())
            if age_s > max_age_s:
                continue
            score = self.decayed_confidence(obs, now=now)
            if score > best_score:
                best_score = score
                best = (zone, obs)
        return best

    def invalidate(self, zone: str, label: str) -> int:
        """Remove stale/refuted memory entries when field re-verification fails."""
        norm_zone = zone.strip().lower()
        norm_label = label.strip().lower()
        to_delete = [
            key
            for key in self._entries
            if (key[0] == norm_zone or norm_zone in key[0]) and key[1] == norm_label
        ]
        for key in to_delete:
            del self._entries[key]
        return len(to_delete)

    def decayed_confidence(
        self, observation: TargetObservation, *, now: datetime | None = None
    ) -> float:
        """Compute exponentially decayed confidence c(t) = c0 * exp(-ln(2) * dt / half_life)."""
        ref = now or self._clock()
        age_s = max(0.0, (ref - observation.source_timestamp).total_seconds())
        decay = math.exp(-math.log(2.0) * age_s / self._decay_half_life_s)
        return round(observation.confidence * decay, 4)

    def snapshot(self) -> Sequence[tuple[str, TargetObservation]]:
        return tuple((zone, obs) for (zone, _, _), obs in self._entries.items())
