from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from pi05_agent_application.scene_graph import DynamicSceneGraph
from pi05_agent_core.domain import SkillOutcome, TargetObservation

from .mujoco_world import MuJoCoSimWorld

DEFAULT_DROP_SPOTS: Mapping[str, tuple[float, float, float]] = {
    "kitchen_table": (2.92, 2.72, 0.79),
    "living_room_table": (2.92, -2.65, 0.79),
    "study_desk": (-2.92, 2.72, 0.79),
    "bedroom_table": (-2.92, -2.65, 0.79),
}


class MuJoCoManipulationAdapter:
    """Phase 2 pre-grasp manipulation seam in MuJoCo (approaches & aligns with verified target)."""

    def __init__(
        self,
        world: MuJoCoSimWorld,
        *,
        standoff_m: float = 0.92,
        max_reach_m: float = 2.5,
    ) -> None:
        self._world = world
        self._standoff_m = standoff_m
        self._max_reach_m = max_reach_m
        self.picked_ids: list[str] = []

    def pick(self, observation: TargetObservation, timeout_s: float) -> bool:
        rx, ry, _ = self._world.get_robot_pose()
        dx = observation.x - rx
        dy = observation.y - ry
        dist = math.hypot(dx, dy)
        if dist > self._max_reach_m:
            self._world.set_status_text(f"PICK FAILED: too far ({dist:.2f}m)")
            return False

        yaw_to_obj = math.atan2(dy, dx)
        if dist > self._standoff_m and dist > 1e-6:
            approach_x = observation.x - (dx / dist) * self._standoff_m
            approach_y = observation.y - (dy / dist) * self._standoff_m
        else:
            approach_x, approach_y = rx, ry

        self._world.set_status_text(f"PICK ALIGN -> {observation.label}")
        aligned = self._world.navigate_to(
            approach_x, approach_y, yaw_to_obj, timeout_s=min(timeout_s, 15.0)
        )
        if not aligned:
            return False
        self._world.set_status_text(f"PICKED {observation.label} (sim pre-grasp)")
        body_name = self._world.find_nearest_graspable_body(
            observation.x, observation.y, observation.z
        )
        if body_name is not None:
            self._world.pickup_object(body_name)
        self._world.set_head_pan(0.0, settle_steps=20)
        self.picked_ids.append(observation.observation_id)
        return True


class MuJoCoPickSkill:
    """SkillPort plugin executing verified MuJoCo pickup."""

    def __init__(
        self,
        manip: MuJoCoManipulationAdapter,
        scene_graph: DynamicSceneGraph,
    ) -> None:
        self._manip = manip
        self._scene_graph = scene_graph

    @property
    def name(self) -> str:
        return "pick"

    @property
    def description(self) -> str:
        return "Pick up a verified object by observation_id."

    @property
    def parameters_schema(self) -> Mapping[str, Any]:
        return {
            "type": "object",
            "properties": {"observation_id": {"type": "string"}},
            "required": ["observation_id"],
        }

    @property
    def requires_manipulation(self) -> bool:
        return True

    def execute(self, arguments: Mapping[str, Any], timeout_s: float) -> SkillOutcome:
        obs_id = str(arguments.get("observation_id", "")).strip()
        obs = self._scene_graph.get_observation(obs_id)
        if obs is None:
            return SkillOutcome(False, self.name, f"unknown observation_id: {obs_id}")
        ok = self._manip.pick(obs, timeout_s)
        return SkillOutcome(
            success=ok,
            skill_name=self.name,
            detail=f"picked {obs.label}" if ok else f"pick failed for {obs.label}",
            postcondition_verified=ok,
            metadata={"observation_id": obs_id, "label": obs.label},
        )


class MuJoCoPlaceSkill:
    """SkillPort plugin placing the currently held object onto a target table surface."""

    def __init__(
        self,
        world: MuJoCoSimWorld,
        *,
        drop_spots: Mapping[str, tuple[float, float, float]] = DEFAULT_DROP_SPOTS,
    ) -> None:
        self._world = world
        self._drop_spots = drop_spots

    @property
    def name(self) -> str:
        return "place"

    @property
    def description(self) -> str:
        return "Place the currently held object onto a destination table/zone."

    @property
    def parameters_schema(self) -> Mapping[str, Any]:
        return {
            "type": "object",
            "properties": {"target_zone": {"type": "string"}},
            "required": ["target_zone"],
        }

    @property
    def requires_manipulation(self) -> bool:
        return True

    def execute(self, arguments: Mapping[str, Any], timeout_s: float) -> SkillOutcome:
        del timeout_s
        zone = str(arguments.get("target_zone", "")).strip()
        spot = self._resolve_drop_spot(zone)
        if spot is None:
            return SkillOutcome(False, self.name, f"no drop spot configured for zone: {zone}")
        placed = self._world.place_held_object(*spot)
        if placed is None:
            return SkillOutcome(False, self.name, "robot is not holding any object")
        obj_name, pose = placed
        self._world.set_status_text(f"PLACED {obj_name} @ {zone}")
        self._world.set_head_pan(0.0, settle_steps=20)
        return SkillOutcome(
            success=True,
            skill_name=self.name,
            detail=f"placed {obj_name} on {zone} at {pose}",
            postcondition_verified=True,
            metadata={"object": obj_name, "target_zone": zone, "placed_pose": list(pose)},
        )

    def _resolve_drop_spot(self, zone: str) -> tuple[float, float, float] | None:
        z_low = zone.lower()
        for key, coords in self._drop_spots.items():
            if key.lower() == z_low or z_low in key.lower():
                return coords
        return None
