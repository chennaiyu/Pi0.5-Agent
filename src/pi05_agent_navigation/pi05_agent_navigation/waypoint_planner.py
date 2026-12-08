from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pi05_agent_core.domain import SearchCandidate, TargetSpec


class WaypointSearchPlanner:
    """Deterministic search planner that prioritizes location hints and deduplicates poses."""

    def __init__(
        self,
        candidates: Sequence[SearchCandidate],
        *,
        candidate_zones: Mapping[str, str] | None = None,
        max_candidates: int = 20,
        dedup_distance_m: float = 0.15,
        dedup_yaw_rad: float = 0.2,
    ) -> None:
        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        self._candidates = tuple(candidates)
        self._candidate_zones = {
            cid: zone.strip().lower() for cid, zone in (candidate_zones or {}).items()
        }
        self._max_candidates = max_candidates
        self._dedup_distance_m = dedup_distance_m
        self._dedup_yaw_rad = dedup_yaw_rad

    def plan(self, target: TargetSpec) -> Sequence[SearchCandidate]:
        """Return deduplicated search candidates, prioritizing target.location_hint if present."""
        deduped = self._deduplicate(self._candidates)
        hint = (target.location_hint or "").strip().lower()
        if not hint:
            return deduped[: self._max_candidates]

        prioritized: list[SearchCandidate] = []
        fallback: list[SearchCandidate] = []
        for candidate in deduped:
            zone = self._candidate_zones.get(candidate.candidate_id, "")
            cid_lower = candidate.candidate_id.lower()
            if hint == zone or hint in cid_lower or (zone and zone in hint):
                prioritized.append(candidate)
            else:
                fallback.append(candidate)
        return tuple((prioritized + fallback)[: self._max_candidates])

    def _deduplicate(
        self, candidates: Sequence[SearchCandidate]
    ) -> tuple[SearchCandidate, ...]:
        kept: list[SearchCandidate] = []
        seen_ids: set[str] = set()
        for candidate in candidates:
            if candidate.candidate_id in seen_ids:
                continue
            if any(self._is_near_duplicate(candidate, existing) for existing in kept):
                continue
            seen_ids.add(candidate.candidate_id)
            kept.append(candidate)
        return tuple(kept)

    def _is_near_duplicate(
        self, a: SearchCandidate, b: SearchCandidate
    ) -> bool:
        if a.frame_id != b.frame_id:
            return False
        dist = math.hypot(a.x - b.x, a.y - b.y)
        yaw_diff = abs((a.yaw - b.yaw + math.pi) % (2.0 * math.pi) - math.pi)
        return dist <= self._dedup_distance_m and yaw_diff <= self._dedup_yaw_rad
