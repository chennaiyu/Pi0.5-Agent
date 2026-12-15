from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from pi05_agent_core.domain import RelationType, SceneEdge, TargetObservation

from .world_memory import InMemoryWorldModel


class DynamicSceneGraph(InMemoryWorldModel):
    """3D Scene Graph extending WorldMemory with robot state, holding status, and spatial relations."""

    def __init__(
        self,
        clock: Callable[[], datetime] | None = None,
        *,
        decay_half_life_s: float = 300.0,
    ) -> None:
        super().__init__(clock=clock, decay_half_life_s=decay_half_life_s)
        self._robot_location: str = "start"
        self._holding_obs_id: str | None = None
        self._obs_by_id: dict[str, TargetObservation] = {}
        self._edges: list[SceneEdge] = []

    @property
    def robot_location(self) -> str:
        return self._robot_location

    @property
    def holding_observation_id(self) -> str | None:
        return self._holding_obs_id

    def set_robot_location(self, zone: str) -> None:
        self._robot_location = zone
        now = self._clock()
        self._edges = [
            e for e in self._edges if not (e.source_id == "robot" and e.relation is RelationType.NEAR)
        ]
        self._edges.append(SceneEdge("robot", RelationType.NEAR, zone, now))

    def remember(self, zone: str, observation: TargetObservation) -> None:
        super().remember(zone, observation)
        self._obs_by_id[observation.observation_id] = observation
        self._replace_object_relation(observation.observation_id, RelationType.ON, zone)

    def invalidate(self, zone: str, label: str) -> int:
        removed = super().invalidate(zone, label)
        if removed > 0:
            norm_zone = zone.strip().lower()
            norm_label = label.strip().lower()
            stale_ids = {
                oid
                for oid, obs in self._obs_by_id.items()
                if obs.label.lower() == norm_label
            }
            self._edges = [
                e
                for e in self._edges
                if not (
                    e.source_id in stale_ids
                    and e.relation is RelationType.ON
                    and (e.target_id.lower() == norm_zone or norm_zone in e.target_id.lower())
                )
            ]
        return removed

    def get_observation(self, observation_id: str) -> TargetObservation | None:
        return self._obs_by_id.get(observation_id)

    def mark_picked(self, observation_id: str) -> None:
        """Update graph when robot picks an object: remove ON(zone), add HOLDING(robot, obj)."""
        self._holding_obs_id = observation_id
        now = self._clock()
        self._edges = [
            e
            for e in self._edges
            if not (e.source_id == observation_id and e.relation is RelationType.ON)
            and not (e.source_id == "robot" and e.relation is RelationType.HOLDING)
        ]
        self._edges.append(SceneEdge("robot", RelationType.HOLDING, observation_id, now))

    def mark_placed(
        self,
        observation_id: str,
        target_zone: str,
        *,
        new_pose: tuple[float, float, float] | None = None,
    ) -> TargetObservation | None:
        """Update graph when robot places a held object onto target_zone."""
        obs = self._obs_by_id.get(observation_id)
        if self._holding_obs_id == observation_id:
            self._holding_obs_id = None
        self._edges = [
            e
            for e in self._edges
            if not (e.source_id == "robot" and e.relation is RelationType.HOLDING)
        ]
        if obs is None:
            return None
        updated = TargetObservation(
            observation_id=obs.observation_id,
            label=obs.label,
            confidence=obs.confidence,
            frame_id=obs.frame_id,
            x=round(new_pose[0], 3) if new_pose is not None else obs.x,
            y=round(new_pose[1], 3) if new_pose is not None else obs.y,
            z=round(new_pose[2], 3) if new_pose is not None else obs.z,
            source_timestamp=self._clock(),
            attributes=obs.attributes,
        )
        # Remove previous zone entry for same label/color so recall finds the new zone
        self._entries = {
            k: v
            for k, v in self._entries.items()
            if not (
                k[1] == updated.label.lower()
                and k[2] == updated.attributes.get("color", "").lower()
            )
        }
        self.remember(target_zone, updated)
        return updated

    def relations(self) -> tuple[SceneEdge, ...]:
        return tuple(self._edges)

    def summary(self) -> dict[str, Any]:
        """Return compact JSON-serializable state snapshot for RUA policy reasoning."""
        now = self._clock()
        objects = [
            {
                "zone": zone,
                "observation_id": obs.observation_id,
                "label": obs.label,
                "color": obs.attributes.get("color", ""),
                "decayed_confidence": self.decayed_confidence(obs, now=now),
                "pose": [obs.x, obs.y, obs.z],
            }
            for zone, obs in self.snapshot()
        ]
        edges = [
            {"source": e.source_id, "relation": e.relation.value, "target": e.target_id}
            for e in self._edges
        ]
        return {
            "robot_location": self._robot_location,
            "holding_observation_id": self._holding_obs_id,
            "objects": objects,
            "relations": edges,
        }

    def _replace_object_relation(
        self, obj_id: str, relation: RelationType, target_id: str
    ) -> None:
        now = self._clock()
        self._edges = [
            e for e in self._edges if not (e.source_id == obj_id and e.relation is relation)
        ]
        self._edges.append(SceneEdge(obj_id, relation, target_id, now))
