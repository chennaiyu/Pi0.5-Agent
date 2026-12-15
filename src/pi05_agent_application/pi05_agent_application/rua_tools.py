from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from pi05_agent_core.domain import (
    AgentCapabilities,
    ReasonCode,
    SafetyPolicy,
    SearchCandidate,
    TargetObservation,
    TargetSpec,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from pi05_agent_core.ports import (
    ManipulationPort,
    NavigationPort,
    SearchPlanner,
    VisionPort,
    WorldMemoryPort,
)

from .scene_graph import DynamicSceneGraph
from .skill_registry import SkillRegistry


class RobotToolRegistry:
    """Standardized, safety-gated RUA Robot Harness wrapping core ports as JSON-Schema tools."""

    def __init__(
        self,
        *,
        planner: SearchPlanner,
        navigator: NavigationPort,
        vision: VisionPort,
        memory: WorldMemoryPort,
        manipulation: ManipulationPort | None = None,
        skill_registry: SkillRegistry | None = None,
        safety: SafetyPolicy | None = None,
        min_confidence: float = 0.75,
    ) -> None:
        self._planner = planner
        self._navigator = navigator
        self._vision = vision
        self._memory = memory
        self._manipulation = manipulation
        self._skills = skill_registry
        self._safety = safety or SafetyPolicy()
        self._min_confidence = min_confidence

        self._current_location: str = "start"
        self._observations_by_id: dict[str, TargetObservation] = {}
        self._specs: dict[str, ToolSpec] = {spec.name: spec for spec in self._build_specs()}

    @property
    def tool_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._specs.values())

    @property
    def current_location(self) -> str:
        return self._current_location

    @property
    def verified_observations(self) -> tuple[TargetObservation, ...]:
        return tuple(self._observations_by_id.values())

    def get_capabilities(self) -> AgentCapabilities:
        caps = ["rua_tool_harness", "vision_scan", "dynamic_world_memory"]
        if isinstance(self._memory, DynamicSceneGraph):
            caps.append("dynamic_scene_graph")
        if self._safety.allow_navigation:
            caps.append("navigation")
        if self._safety.allow_manipulation and (
            self._manipulation is not None or self._skills is not None
        ):
            caps.append("manipulation")
        if self._skills is not None:
            caps.extend(f"skill:{sname}" for sname in self._skills.list_names())
        return AgentCapabilities(
            capabilities=tuple(caps),
            enabled_tools=tuple(self._specs.keys()),
            manipulation_allowed=self._safety.allow_manipulation,
        )

    def execute(self, call: ToolCall, *, timeout_s: float) -> ToolResult:
        """Execute a whitelisted, safety-checked tool call and measure latency."""
        t0 = time.perf_counter()
        spec = self._specs.get(call.name)
        if spec is None:
            return self._error_result(call, f"unknown tool: {call.name}", t0)
        if spec.requires_navigation and not self._safety.allow_navigation:
            return self._error_result(
                call,
                "navigation disabled by safety policy",
                t0,
                reason_code=ReasonCode.CAPABILITY_DISABLED,
            )
        if spec.requires_manipulation and not self._safety.allow_manipulation:
            return self._error_result(
                call,
                "manipulation disabled by safety policy",
                t0,
                reason_code=ReasonCode.CAPABILITY_DISABLED,
            )

        try:
            output = self._dispatch(call.name)(call.arguments, timeout_s)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                success=bool(output.get("ok", True)),
                output=output,
                error=str(output.get("error", "")),
                latency_ms=self._elapsed_ms(t0),
            )
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            return self._error_result(call, str(exc), t0)

    def _error_result(
        self,
        call: ToolCall,
        error: str,
        t0: float,
        *,
        reason_code: ReasonCode | None = None,
    ) -> ToolResult:
        output = {"reason_code": reason_code.value} if reason_code is not None else {}
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            success=False,
            output=output,
            error=error,
            latency_ms=self._elapsed_ms(t0),
        )

    def _dispatch(
        self, name: str
    ) -> Callable[[Mapping[str, Any], float], dict[str, Any]]:
        handlers: dict[str, Callable[[Mapping[str, Any], float], dict[str, Any]]] = {
            "list_zones": self._tool_list_zones,
            "scene_summary": self._tool_scene_summary,
            "memory_query": self._tool_memory_query,
            "memory_invalidate": self._tool_memory_invalidate,
            "nav_goto": self._tool_nav_goto,
            "vision_scan": self._tool_vision_scan,
            "manip_pick": self._tool_manip_pick,
            "execute_skill": self._tool_execute_skill,
        }
        return handlers[name]

    def _tool_scene_summary(
        self, args: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        del args, timeout_s
        if isinstance(self._memory, DynamicSceneGraph):
            summary = self._memory.summary()
            summary["ok"] = True
            if self._skills is not None:
                summary["available_skills"] = list(self._skills.list_names())
            return summary
        return {
            "ok": True,
            "robot_location": self._current_location,
            "objects": [
                {"zone": z, "label": o.label, "pose": [o.x, o.y, o.z]}
                for z, o in self._memory.snapshot()
            ],
        }

    def _tool_list_zones(
        self, args: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        del timeout_s
        hint = str(args.get("location_hint", "")).strip() or None
        candidates = self._planner.plan(TargetSpec(label="any", location_hint=hint))
        return {
            "ok": True,
            "current_location": self._current_location,
            "zones": [
                {"candidate_id": c.candidate_id, "x": c.x, "y": c.y, "yaw": c.yaw}
                for c in candidates
            ],
        }

    def _tool_memory_query(
        self, args: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        del timeout_s
        label = str(args.get("label", "")).strip().lower()
        if not label:
            return {"ok": False, "error": "label is required"}
        color = str(args.get("color", "")).strip().lower()
        max_age_s = float(args.get("max_age_s", self._safety.memory_ttl_s))
        attrs = {"color": color} if color else {}
        recalled = self._memory.recall(TargetSpec(label=label, attributes=attrs), max_age_s)
        if recalled is None:
            return {"ok": True, "found": False}
        zone, obs = recalled
        return {
            "ok": True,
            "found": True,
            "zone": zone,
            "observation_id": obs.observation_id,
            "label": obs.label,
            "confidence": obs.confidence,
            "pose": {"frame_id": obs.frame_id, "x": obs.x, "y": obs.y, "z": obs.z},
        }

    def _tool_memory_invalidate(
        self, args: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        del timeout_s
        zone = str(args.get("zone", "")).strip()
        label = str(args.get("label", "")).strip()
        if not zone or not label:
            return {"ok": False, "error": "zone and label are required"}
        removed = self._memory.invalidate(zone, label)
        return {"ok": True, "removed": removed, "zone": zone, "label": label}

    def _tool_nav_goto(
        self, args: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        zone = str(args.get("zone", "")).strip()
        if not zone:
            return {"ok": False, "error": "zone is required"}
        candidate = self._resolve_candidate(zone)
        if candidate is None:
            return {"ok": False, "error": f"unknown zone: {zone}"}
        reached = self._navigator.navigate(candidate, timeout_s)
        if reached:
            self._current_location = candidate.candidate_id
            if isinstance(self._memory, DynamicSceneGraph):
                self._memory.set_robot_location(candidate.candidate_id)
        return {
            "ok": reached,
            "arrived": reached,
            "location": candidate.candidate_id,
            "error": "" if reached else f"navigation failed for {candidate.candidate_id}",
        }

    def _tool_vision_scan(
        self, args: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        label = str(args.get("label", "")).strip().lower()
        if not label:
            return {"ok": False, "error": "label is required"}
        color = str(args.get("color", "")).strip().lower()
        attrs = {"color": color} if color else {}
        raw_obs = tuple(self._vision.observe(TargetSpec(label=label, attributes=attrs), timeout_s))
        verified = [o for o in raw_obs if o.confidence >= self._min_confidence]
        if not verified:
            return {
                "ok": True,
                "verified": False,
                "location": self._current_location,
                "rejected_count": len(raw_obs),
            }
        best = max(verified, key=lambda item: item.confidence)
        self._observations_by_id[best.observation_id] = best
        self._memory.remember(self._current_location, best)
        return {
            "ok": True,
            "verified": True,
            "location": self._current_location,
            "observation_id": best.observation_id,
            "label": best.label,
            "confidence": best.confidence,
            "pose": {"frame_id": best.frame_id, "x": best.x, "y": best.y, "z": best.z},
            "attributes": dict(best.attributes),
        }

    def _tool_manip_pick(
        self, args: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        if self._manipulation is None:
            return {
                "ok": False,
                "reason_code": ReasonCode.PROVIDER_UNAVAILABLE.value,
                "error": "no manipulation adapter configured",
            }
        obs_id = str(args.get("observation_id", "")).strip()
        obs = self._observations_by_id.get(obs_id)
        if obs is None:
            return {"ok": False, "error": f"unverified or unknown observation_id: {obs_id}"}
        picked = self._manipulation.pick(obs, timeout_s)
        if picked and isinstance(self._memory, DynamicSceneGraph):
            self._memory.mark_picked(obs.observation_id)
        return {
            "ok": picked,
            "picked": picked,
            "observation_id": obs.observation_id,
            "label": obs.label,
            "error": "" if picked else f"manipulation failed for {obs.label}",
        }

    def _tool_execute_skill(
        self, args: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        if self._skills is None:
            return {
                "ok": False,
                "reason_code": ReasonCode.PROVIDER_UNAVAILABLE.value,
                "error": "no skill_registry configured",
            }
        skill_name = str(args.get("skill_name", "")).strip()
        raw_params = args.get("arguments", {})
        params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
        outcome = self._skills.execute(skill_name, params, timeout_s=timeout_s)
        result: dict[str, Any] = {
            "ok": outcome.success,
            "skill_name": outcome.skill_name,
            "detail": outcome.detail,
            "postcondition_verified": outcome.postcondition_verified,
            "metadata": dict(outcome.metadata),
            "error": "" if outcome.success else outcome.detail,
        }
        if "reason_code" in outcome.metadata:
            result["reason_code"] = outcome.metadata["reason_code"]
        return result

    def _resolve_candidate(self, zone: str) -> SearchCandidate | None:
        all_candidates = self._planner.plan(TargetSpec(label="any", location_hint=zone))
        zone_lower = zone.lower()
        for candidate in all_candidates:
            if candidate.candidate_id.lower() == zone_lower:
                return candidate
        for candidate in all_candidates:
            if zone_lower in candidate.candidate_id.lower():
                return candidate
        return all_candidates[0] if all_candidates else None

    @staticmethod
    def _elapsed_ms(start: float) -> float:
        return round((time.perf_counter() - start) * 1000.0, 2)

    @staticmethod
    def _build_specs() -> tuple[ToolSpec, ...]:
        return (
            ToolSpec(
                name="list_zones",
                description="List reachable room/table waypoints, optionally prioritized by location_hint.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "location_hint": {
                            "type": "string",
                            "description": "Optional room hint (kitchen, living_room, study, bedroom).",
                        }
                    },
                },
            ),
            ToolSpec(
                name="memory_query",
                description="Query short-term 3D spatial memory for a previously observed object.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "description": "Canonical object label (cup, apple, bottle, box, book)."},
                        "color": {"type": "string", "description": "Optional color attribute (red, blue, green, yellow)."},
                        "max_age_s": {"type": "number", "description": "Maximum allowed age in seconds."},
                    },
                    "required": ["label"],
                },
            ),
            ToolSpec(
                name="memory_invalidate",
                description="Invalidate stale spatial memory when field verification shows an object is no longer there.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "zone": {"type": "string", "description": "Zone or waypoint ID where object was missing."},
                        "label": {"type": "string", "description": "Object label to invalidate."},
                    },
                    "required": ["zone", "label"],
                },
            ),
            ToolSpec(
                name="nav_goto",
                description="Navigate the mobile robot base to a room or waypoint ID.",
                parameters_schema={
                    "type": "object",
                    "properties": {"zone": {"type": "string", "description": "Target zone or candidate_id."}},
                    "required": ["zone"],
                },
                requires_navigation=True,
            ),
            ToolSpec(
                name="vision_scan",
                description="Scan current viewpoint with RGB-D 3D verification and multi-frame consistency.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "description": "Object label to search for."},
                        "color": {"type": "string", "description": "Optional color attribute."},
                    },
                    "required": ["label"],
                },
            ),
            ToolSpec(
                name="scene_summary",
                description="Inspect the current dynamic 3D scene graph (robot location, holding status, known objects and relations).",
                parameters_schema={"type": "object", "properties": {}},
            ),
            ToolSpec(
                name="manip_pick",
                description="Execute Phase 2 manipulation/VLA pick skill on a verified observation_id.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "observation_id": {"type": "string", "description": "Verified observation_id from vision_scan."},
                    },
                    "required": ["observation_id"],
                },
                requires_manipulation=True,
            ),
            ToolSpec(
                name="execute_skill",
                description="Invoke any registered robot skill plugin (e.g. pick, place, open_drawer, vla_skill) with precondition and safety checks.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "skill_name": {"type": "string", "description": "Registered skill name such as 'pick' or 'place'."},
                        "arguments": {"type": "object", "description": "Skill-specific parameters."},
                    },
                    "required": ["skill_name"],
                },
                requires_manipulation=True,
            ),
        )
