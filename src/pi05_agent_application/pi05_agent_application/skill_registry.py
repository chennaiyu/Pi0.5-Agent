from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pi05_agent_core.domain import ReasonCode, SafetyPolicy, SkillOutcome, ToolSpec
from pi05_agent_core.ports import SkillPort

from .scene_graph import DynamicSceneGraph


class SkillRegistry:
    """Pluggable skill registry enforcing SafetyPolicy, preconditions, and SceneGraph updates."""

    def __init__(
        self,
        *,
        scene_graph: DynamicSceneGraph,
        safety: SafetyPolicy | None = None,
    ) -> None:
        self._scene_graph = scene_graph
        self._safety = safety or SafetyPolicy()
        self._skills: dict[str, SkillPort] = {}

    def register(self, skill: SkillPort) -> None:
        """Register or replace a skill plugin by its canonical name."""
        self._skills[skill.name] = skill

    def list_names(self) -> tuple[str, ...]:
        return tuple(self._skills.keys())

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(
            ToolSpec(
                name=skill.name,
                description=skill.description,
                parameters_schema=skill.parameters_schema,
                requires_manipulation=skill.requires_manipulation,
            )
            for skill in self._skills.values()
        )

    def execute(
        self,
        skill_name: str,
        arguments: Mapping[str, Any],
        *,
        timeout_s: float,
    ) -> SkillOutcome:
        """Check safety gate and symbolic preconditions, execute skill, and update SceneGraph."""
        skill = self._skills.get(skill_name)
        if skill is None:
            return SkillOutcome(
                success=False,
                skill_name=skill_name,
                detail=f"unknown skill: {skill_name}",
            )
        if skill.requires_manipulation and not self._safety.allow_manipulation:
            return SkillOutcome(
                success=False,
                skill_name=skill_name,
                detail="manipulation disabled by safety policy",
                metadata={"reason_code": ReasonCode.CAPABILITY_DISABLED.value},
            )

        ok_pre, pre_err = self._check_preconditions(skill_name, arguments)
        if not ok_pre:
            return SkillOutcome(
                success=False,
                skill_name=skill_name,
                detail=f"precondition failed: {pre_err}",
            )

        outcome = skill.execute(arguments, timeout_s)
        if outcome.success:
            self._sync_scene_graph(skill_name, arguments, outcome)
        return outcome

    def _check_preconditions(
        self, skill_name: str, arguments: Mapping[str, Any]
    ) -> tuple[bool, str]:
        if skill_name == "pick":
            if self._scene_graph.holding_observation_id is not None:
                return False, f"already holding {self._scene_graph.holding_observation_id}"
            obs_id = str(arguments.get("observation_id", "")).strip()
            if not obs_id or self._scene_graph.get_observation(obs_id) is None:
                return False, f"unverified observation_id: {obs_id}"
        elif skill_name == "place":
            if self._scene_graph.holding_observation_id is None:
                return False, "not holding any object to place"
            target_zone = str(arguments.get("target_zone", "")).strip()
            if not target_zone:
                return False, "target_zone is required"
        return True, ""

    def _sync_scene_graph(
        self,
        skill_name: str,
        arguments: Mapping[str, Any],
        outcome: SkillOutcome,
    ) -> None:
        if skill_name == "pick":
            obs_id = str(arguments.get("observation_id", "")).strip()
            if obs_id:
                self._scene_graph.mark_picked(obs_id)
        elif skill_name == "place":
            held_id = self._scene_graph.holding_observation_id
            target_zone = str(arguments.get("target_zone", self._scene_graph.robot_location))
            raw_pose = outcome.metadata.get("placed_pose")
            pose: tuple[float, float, float] | None = None
            if isinstance(raw_pose, (list, tuple)) and len(raw_pose) == 3:
                pose = (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))
            if held_id is not None:
                self._scene_graph.mark_placed(held_id, target_zone, new_pose=pose)
