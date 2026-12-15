from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pi05_agent_core.domain import (
    AgentCapabilities,
    AgentStep,
    PolicyDecision,
    ReasonCode,
    RUARunMetrics,
    RUARunResult,
    SafetyPolicy,
    SearchCandidate,
    TargetObservation,
    TargetSpec,
    TaskEvent,
    TaskFeedback,
    TaskRequest,
    TaskResult,
    TaskState,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from pi05_agent_core.ports import (
    EventSink,
    FeedbackSink,
    GoalParser,
    ManipulationPort,
    NavigationPort,
    RUAPolicyPort,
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
            for sname in self._skills.list_names():
                caps.append(f"skill:{sname}")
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
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                success=False,
                error=f"unknown tool: {call.name}",
                latency_ms=self._elapsed_ms(t0),
            )
        if spec.requires_navigation and not self._safety.allow_navigation:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                success=False,
                output={"reason_code": ReasonCode.CAPABILITY_DISABLED.value},
                error="navigation disabled by safety policy",
                latency_ms=self._elapsed_ms(t0),
            )
        if spec.requires_manipulation and not self._safety.allow_manipulation:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                success=False,
                output={"reason_code": ReasonCode.CAPABILITY_DISABLED.value},
                error="manipulation disabled by safety policy",
                latency_ms=self._elapsed_ms(t0),
            )

        try:
            handler = self._dispatch(call.name)
            output = handler(call.arguments, timeout_s)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                success=bool(output.get("ok", True)),
                output=output,
                error=str(output.get("error", "")),
                latency_ms=self._elapsed_ms(t0),
            )
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                success=False,
                error=str(exc),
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
                {
                    "candidate_id": c.candidate_id,
                    "x": c.x,
                    "y": c.y,
                    "yaw": c.yaw,
                }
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
        target = TargetSpec(label=label, attributes=attrs)
        raw_obs = tuple(self._vision.observe(target, timeout_s))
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
                    "properties": {
                        "zone": {"type": "string", "description": "Target zone or candidate_id."},
                    },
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


class DeterministicRUAPolicy:
    """Offline ReAct policy supporting multi-target goals, memory invalidation, pick, and pick-and-place."""

    _SPLIT_PATTERN = re.compile(r"(?:然后|再|并且|以及|和|,|，|;|\band\b|\bthen\b)", re.IGNORECASE)
    _PICK_HINTS = ("抓", "拿", "取", "pick", "grasp", "grab")
    _PLACE_SPLIT = re.compile(r"(?:放到|放回|放在|搬到|移到|送到|place\s+(?:it\s+)?(?:in|on|at)\s+|put\s+(?:it\s+)?(?:in|on|at)\s+)", re.IGNORECASE)

    def __init__(self, parser: GoalParser) -> None:
        self._parser = parser
        self._initialized_goal: str | None = None
        # Each subgoal: (TargetSpec, want_pick, place_zone_hint_or_None)
        self._subgoals: list[tuple[TargetSpec, bool, str | None]] = []
        self._subgoal_idx = 0
        self._checked_memory = False
        self._memory_zone: str | None = None
        self._zones_queue: list[str] = []
        self._visited_for_subgoal: set[str] = set()
        self._current_zone: str | None = None
        self._verified_obs_id: str | None = None
        self._holding_obs_id: str | None = None
        self._need_invalidate_zone: str | None = None

    def decide(
        self,
        *,
        goal: str,
        tool_specs: Sequence[ToolSpec],
        trace: Sequence[AgentStep],
        capabilities: AgentCapabilities,
    ) -> PolicyDecision:
        del tool_specs
        if not trace or self._initialized_goal != goal:
            self._reset(goal)

        if not self._subgoals:
            return PolicyDecision(
                thought="Goal is empty or unparseable.",
                finish=True,
                success=False,
                reason=ReasonCode.INVALID_GOAL,
                detail="goal is empty",
            )

        self._ingest_last_step(trace)

        if self._subgoal_idx >= len(self._subgoals):
            return PolicyDecision(
                thought="All sub-goals verified and completed.",
                finish=True,
                success=True,
                reason=ReasonCode.SUCCESS,
                detail=f"completed {len(self._subgoals)} sub-goal(s)",
            )

        target, want_pick, place_zone = self._subgoals[self._subgoal_idx]

        # If holding an object that needs to be placed at place_zone
        if self._holding_obs_id is not None and place_zone is not None:
            if self._current_zone is None or place_zone not in self._current_zone.lower():
                return PolicyDecision(
                    thought=f"Holding '{target.label}'; navigating to destination '{place_zone}' to place it.",
                    tool_call=ToolCall(
                        call_id=f"call-{uuid4().hex[:6]}",
                        name="nav_goto",
                        arguments={"zone": place_zone},
                    ),
                )
            return PolicyDecision(
                thought=f"Arrived at '{self._current_zone}'; executing 'place' skill.",
                tool_call=ToolCall(
                    call_id=f"call-{uuid4().hex[:6]}",
                    name="execute_skill",
                    arguments={
                        "skill_name": "place",
                        "arguments": {"target_zone": self._current_zone},
                    },
                ),
            )

        # If field re-verification refuted memory, explicitly invalidate stale memory first
        if self._need_invalidate_zone is not None:
            stale_zone = self._need_invalidate_zone
            self._need_invalidate_zone = None
            return PolicyDecision(
                thought=f"Object '{target.label}' missing at remembered zone '{stale_zone}'; invalidating stale memory.",
                tool_call=ToolCall(
                    call_id=f"call-{uuid4().hex[:6]}",
                    name="memory_invalidate",
                    arguments={"zone": stale_zone, "label": target.label},
                ),
            )

        # If target is verified and pick is requested, invoke skill or manip_pick
        if self._verified_obs_id is not None and want_pick:
            if not capabilities.manipulation_allowed:
                return PolicyDecision(
                    thought="Manipulation requested but disabled by SafetyPolicy.",
                    finish=True,
                    success=False,
                    reason=ReasonCode.CAPABILITY_DISABLED,
                    detail="manipulation disabled by safety policy",
                )
            obs_id = self._verified_obs_id
            if "skill:pick" in capabilities.capabilities:
                return PolicyDecision(
                    thought=f"Target '{target.label}' verified ({obs_id}); invoking registered 'pick' skill.",
                    tool_call=ToolCall(
                        call_id=f"call-{uuid4().hex[:6]}",
                        name="execute_skill",
                        arguments={"skill_name": "pick", "arguments": {"observation_id": obs_id}},
                    ),
                )
            return PolicyDecision(
                thought=f"Target '{target.label}' verified ({obs_id}); invoking manip_pick.",
                tool_call=ToolCall(
                    call_id=f"call-{uuid4().hex[:6]}",
                    name="manip_pick",
                    arguments={"observation_id": obs_id},
                ),
            )

        # Step A: Check spatial memory first for current sub-goal
        if not self._checked_memory:
            self._checked_memory = True
            args: dict[str, Any] = {"label": target.label}
            if "color" in target.attributes:
                args["color"] = target.attributes["color"]
            return PolicyDecision(
                thought=f"Checking spatial memory for '{target.label}' before exploring.",
                tool_call=ToolCall(
                    call_id=f"call-{uuid4().hex[:6]}",
                    name="memory_query",
                    arguments=args,
                ),
            )

        # Step B: Fetch prioritized zones if we don't have a queue yet
        if not self._zones_queue:
            hint = self._memory_zone or target.location_hint or ""
            return PolicyDecision(
                thought=f"Listing candidate zones (hint='{hint}') for '{target.label}'.",
                tool_call=ToolCall(
                    call_id=f"call-{uuid4().hex[:6]}",
                    name="list_zones",
                    arguments={"location_hint": hint} if hint else {},
                ),
            )

        # Step C: Pick next unvisited zone
        next_zone = next(
            (z for z in self._zones_queue if z not in self._visited_for_subgoal),
            None,
        )
        if next_zone is None:
            return PolicyDecision(
                thought=f"Exhausted all candidate zones without verifying '{target.label}'.",
                finish=True,
                success=False,
                reason=ReasonCode.TARGET_NOT_FOUND,
                detail=f"target not found: {target.label}",
            )

        if self._current_zone != next_zone:
            return PolicyDecision(
                thought=f"Navigating to '{next_zone}' to inspect for '{target.label}'.",
                tool_call=ToolCall(
                    call_id=f"call-{uuid4().hex[:6]}",
                    name="nav_goto",
                    arguments={"zone": next_zone},
                ),
            )

        # Already at next_zone -> scan with RGB-D + multi-frame verification
        scan_args: dict[str, Any] = {"label": target.label}
        if "color" in target.attributes:
            scan_args["color"] = target.attributes["color"]
        return PolicyDecision(
            thought=f"At '{next_zone}'; scanning with RGB-D 3D verification for '{target.label}'.",
            tool_call=ToolCall(
                call_id=f"call-{uuid4().hex[:6]}",
                name="vision_scan",
                arguments=scan_args,
            ),
        )

    def _reset(self, goal: str) -> None:
        self._initialized_goal = goal
        self._subgoals = self._decompose_goal(goal)
        self._subgoal_idx = 0
        self._reset_subgoal_state()

    def _reset_subgoal_state(self) -> None:
        self._checked_memory = False
        self._memory_zone = None
        self._zones_queue = []
        self._visited_for_subgoal = set()
        self._verified_obs_id = None
        self._holding_obs_id = None
        self._need_invalidate_zone = None

    def _decompose_goal(self, goal: str) -> list[tuple[TargetSpec, bool, str | None]]:
        cleaned = goal.strip()
        if not cleaned:
            return []
        global_pick = any(h in cleaned.lower() for h in self._PICK_HINTS)
        parts = [p.strip() for p in self._SPLIT_PATTERN.split(cleaned) if p.strip()]
        subgoals: list[tuple[TargetSpec, bool, str | None]] = []
        for part in parts:
            place_split = self._PLACE_SPLIT.split(part, maxsplit=1)
            src_part = place_split[0].strip()
            place_zone: str | None = None
            if len(place_split) == 2 and place_split[1].strip():
                dest_spec = self._parser.parse(place_split[1].strip())
                place_zone = dest_spec.location_hint or place_split[1].strip()

            if not src_part and place_zone and subgoals:
                prev_spec, _, _ = subgoals[-1]
                subgoals[-1] = (prev_spec, True, place_zone)
                continue

            try:
                spec = self._parser.parse(src_part)
            except ValueError:
                continue
            if spec.label in {"抓起来", "拿起来", "起来", "pick", "grasp"} and subgoals:
                prev_spec, _, prev_place = subgoals[-1]
                subgoals[-1] = (prev_spec, True, place_zone or prev_place)
                continue
            want_pick = (place_zone is not None) or any(h in src_part.lower() for h in self._PICK_HINTS)
            subgoals.append((spec, want_pick, place_zone))

        if not subgoals:
            subgoals.append((self._parser.parse(cleaned), global_pick, None))
        elif global_pick and not any(flag for _, flag, _ in subgoals):
            last_spec, _, last_place = subgoals[-1]
            subgoals[-1] = (last_spec, True, last_place)
        return subgoals

    def _ingest_last_step(self, trace: Sequence[AgentStep]) -> None:
        if not trace:
            return
        last = trace[-1]
        res = last.tool_result
        if res is None:
            return

        if res.name == "memory_query" and res.success:
            if res.output.get("found"):
                self._memory_zone = str(res.output["zone"])
        elif res.name == "list_zones" and res.success:
            zones_raw = res.output.get("zones", [])
            if isinstance(zones_raw, list):
                self._zones_queue = [
                    str(item["candidate_id"]) for item in zones_raw if isinstance(item, dict)
                ]
        elif res.name == "nav_goto":
            if res.success:
                self._current_zone = str(res.output.get("location", ""))
            else:
                failed_zone = str(last.tool_call.arguments.get("zone", "")) if last.tool_call else ""
                if failed_zone:
                    self._visited_for_subgoal.add(failed_zone)
        elif res.name == "vision_scan" and res.success:
            loc = str(res.output.get("location", self._current_zone or ""))
            self._visited_for_subgoal.add(loc)
            if res.output.get("verified"):
                obs_id = str(res.output["observation_id"])
                _, want_pick, _ = self._subgoals[self._subgoal_idx]
                if want_pick:
                    self._verified_obs_id = obs_id
                else:
                    self._subgoal_idx += 1
                    self._reset_subgoal_state()
            elif self._memory_zone and loc == self._memory_zone:
                self._need_invalidate_zone = self._memory_zone
                self._memory_zone = None
        elif res.name == "manip_pick":
            if res.success:
                _, _, place_zone = self._subgoals[self._subgoal_idx]
                if place_zone is not None:
                    self._holding_obs_id = self._verified_obs_id
                    self._verified_obs_id = None
                else:
                    self._subgoal_idx += 1
                    self._reset_subgoal_state()
            else:
                self._verified_obs_id = None
        elif res.name == "execute_skill":
            skill_name = str(res.output.get("skill_name", ""))
            if res.success and skill_name == "pick":
                _, _, place_zone = self._subgoals[self._subgoal_idx]
                if place_zone is not None:
                    self._holding_obs_id = self._verified_obs_id
                    self._verified_obs_id = None
                else:
                    self._subgoal_idx += 1
                    self._reset_subgoal_state()
            elif res.success and skill_name == "place":
                self._subgoal_idx += 1
                self._reset_subgoal_state()
            elif not res.success:
                self._verified_obs_id = None


class OpenAICompatibleRUAPolicy:
    """LLM-driven ReAct tool-calling policy (OpenAI / Qwen / DeepSeek / Ollama) with safe fallback."""

    def __init__(
        self,
        *,
        fallback: RUAPolicyPort,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        timeout_s: float = 12.0,
    ) -> None:
        self._fallback = fallback
        self._base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._model = model
        self._timeout_s = timeout_s

    def decide(
        self,
        *,
        goal: str,
        tool_specs: Sequence[ToolSpec],
        trace: Sequence[AgentStep],
        capabilities: AgentCapabilities,
    ) -> PolicyDecision:
        if not self._api_key:
            return self._fallback.decide(
                goal=goal, tool_specs=tool_specs, trace=trace, capabilities=capabilities
            )
        try:
            return self._call_llm(goal, tool_specs, trace, capabilities)
        except (
            urllib.error.URLError,
            TimeoutError,
            TypeError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
        ):
            return self._fallback.decide(
                goal=goal, tool_specs=tool_specs, trace=trace, capabilities=capabilities
            )

    def _call_llm(
        self,
        goal: str,
        tool_specs: Sequence[ToolSpec],
        trace: Sequence[AgentStep],
        capabilities: AgentCapabilities,
    ) -> PolicyDecision:
        system_msg = (
            "You are a Robot-Use Agent (RUA) controlling a mobile robot through verified tools. "
            "Always query spatial memory first, field-verify with vision_scan, invalidate stale memory "
            "if an object is missing, and never call manip_pick when manipulation_allowed is false. "
            f"Current capabilities: {capabilities}. "
            "When finished, respond with JSON: {\"success\": true/false, \"reason\": \"SUCCESS|TARGET_NOT_FOUND|CAPABILITY_DISABLED\", \"detail\": \"...\"}."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": goal},
        ]
        for step in trace:
            if step.tool_call is not None:
                messages.append(
                    {
                        "role": "assistant",
                        "content": step.thought or "",
                        "tool_calls": [
                            {
                                "id": step.tool_call.call_id,
                                "type": "function",
                                "function": {
                                    "name": step.tool_call.name,
                                    "arguments": json.dumps(dict(step.tool_call.arguments)),
                                },
                            }
                        ],
                    }
                )
                if step.tool_result is not None:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": step.tool_result.call_id,
                            "content": json.dumps(
                                {
                                    "success": step.tool_result.success,
                                    "output": dict(step.tool_result.output),
                                    "error": step.tool_result.error,
                                }
                            ),
                        }
                    )

        payload = json.dumps(
            {
                "model": self._model,
                "temperature": 0.0,
                "messages": messages,
                "tools": [spec.to_openai_tool() for spec in tool_specs],
                "tool_choice": "auto",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        return self._parse_message(msg)

    @staticmethod
    def _parse_message(msg: Mapping[str, Any]) -> PolicyDecision:
        thought = str(msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            first = tool_calls[0]
            fn = first["function"]
            raw_args = fn.get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            if not isinstance(args, dict):
                raise TypeError("tool arguments must be a JSON object")
            return PolicyDecision(
                thought=thought or f"Calling tool {fn['name']}",
                tool_call=ToolCall(
                    call_id=str(first.get("id") or f"call-{uuid4().hex[:6]}"),
                    name=str(fn["name"]),
                    arguments=args,
                ),
            )

        # Terminal answer
        try:
            parsed = json.loads(thought)
            if isinstance(parsed, dict):
                ok = bool(parsed.get("success", False))
                reason_str = str(parsed.get("reason", "SUCCESS" if ok else "TARGET_NOT_FOUND"))
                reason = ReasonCode(reason_str) if reason_str in ReasonCode._value2member_map_ else (
                    ReasonCode.SUCCESS if ok else ReasonCode.TARGET_NOT_FOUND
                )
                return PolicyDecision(
                    thought=thought,
                    finish=True,
                    success=ok,
                    reason=reason,
                    detail=str(parsed.get("detail", "")),
                )
        except json.JSONDecodeError:
            pass
        return PolicyDecision(
            thought=thought,
            finish=True,
            success=True,
            reason=ReasonCode.SUCCESS,
            detail=thought or "completed",
        )


class RUAAgentRunner:
    """Bounded, auditable ReAct execution loop with safety gating and quantitative metrics."""

    def __init__(
        self,
        *,
        registry: RobotToolRegistry,
        policy: RUAPolicyPort,
        events: EventSink,
        feedback: FeedbackSink | None = None,
        max_steps: int = 24,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self._registry = registry
        self._policy = policy
        self._events = events
        self._feedback = feedback
        self._max_steps = max_steps
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def run(
        self,
        request: TaskRequest,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> RUARunResult:
        cancelled = is_cancelled or (lambda: False)
        t_start = time.perf_counter()
        trace: list[AgentStep] = []
        policy_calls = 0
        tool_calls = 0
        memory_hits = 0
        memory_invalidations = 0
        recoveries = 0

        self._emit(request, TaskState.RECEIVED, detail=request.natural_language_goal, progress=0.05)
        capabilities = self._registry.get_capabilities()

        for step_idx in range(1, self._max_steps + 1):
            if cancelled():
                return self._finish(
                    request,
                    trace,
                    False,
                    ReasonCode.CANCELLED,
                    "task cancelled",
                    t_start,
                    policy_calls,
                    tool_calls,
                    memory_hits,
                    memory_invalidations,
                    recoveries,
                )
            if self._clock() >= request.deadline:
                return self._finish(
                    request,
                    trace,
                    False,
                    ReasonCode.TIMEOUT,
                    "deadline exceeded",
                    t_start,
                    policy_calls,
                    tool_calls,
                    memory_hits,
                    memory_invalidations,
                    recoveries,
                )

            policy_calls += 1
            decision = self._policy.decide(
                goal=request.natural_language_goal,
                tool_specs=self._registry.tool_specs,
                trace=trace,
                capabilities=capabilities,
            )

            if decision.finish or decision.tool_call is None:
                trace.append(AgentStep(step_index=step_idx, thought=decision.thought))
                return self._finish(
                    request,
                    trace,
                    decision.success,
                    decision.reason,
                    decision.detail or decision.thought,
                    t_start,
                    policy_calls,
                    tool_calls,
                    memory_hits,
                    memory_invalidations,
                    recoveries,
                )

            call = decision.tool_call
            tool_calls += 1
            remaining_s = max(1.0, (request.deadline - self._clock()).total_seconds())
            state = self._state_for_tool(call.name)
            progress = min(0.95, 0.10 + 0.85 * (step_idx / self._max_steps))
            self._emit(
                request,
                state,
                detail=f"{call.name}({dict(call.arguments)})",
                progress=progress,
                location=self._registry.current_location,
                attempts=tool_calls,
            )

            result = self._registry.execute(call, timeout_s=remaining_s)
            trace.append(
                AgentStep(
                    step_index=step_idx,
                    thought=decision.thought,
                    tool_call=call,
                    tool_result=result,
                )
            )

            if call.name == "memory_query" and result.success and result.output.get("found"):
                memory_hits += 1
            elif call.name == "memory_invalidate" and result.success:
                memory_invalidations += 1
                recoveries += 1
                self._emit(
                    request,
                    TaskState.RECOVERING,
                    detail=f"invalidated stale memory at {call.arguments.get('zone', '')}",
                    progress=progress,
                    location=self._registry.current_location,
                    attempts=tool_calls,
                )
            elif not result.success:
                recoveries += 1
                if result.output.get("reason_code") == ReasonCode.CAPABILITY_DISABLED.value:
                    return self._finish(
                        request,
                        trace,
                        False,
                        ReasonCode.CAPABILITY_DISABLED,
                        result.error,
                        t_start,
                        policy_calls,
                        tool_calls,
                        memory_hits,
                        memory_invalidations,
                        recoveries,
                    )

        return self._finish(
            request,
            trace,
            False,
            ReasonCode.TIMEOUT,
            f"max_steps ({self._max_steps}) reached",
            t_start,
            policy_calls,
            tool_calls,
            memory_hits,
            memory_invalidations,
            recoveries,
        )

    def _finish(
        self,
        request: TaskRequest,
        trace: list[AgentStep],
        success: bool,
        reason: ReasonCode,
        detail: str,
        t_start: float,
        policy_calls: int,
        tool_calls: int,
        memory_hits: int,
        memory_invalidations: int,
        recoveries: int,
    ) -> RUARunResult:
        state = (
            TaskState.COMPLETE
            if success
            else (TaskState.CANCELLED if reason is ReasonCode.CANCELLED else TaskState.FAILED)
        )
        self._emit(
            request,
            state,
            detail=detail,
            progress=1.0,
            location=self._registry.current_location,
            attempts=tool_calls,
        )
        metrics = RUARunMetrics(
            total_steps=len(trace),
            tool_calls=tool_calls,
            policy_calls=policy_calls,
            total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            memory_hits=memory_hits,
            memory_invalidations=memory_invalidations,
            recoveries=recoveries,
        )
        task_result = TaskResult(
            success=success,
            reason=reason,
            observations=self._registry.verified_observations,
            detail=detail,
        )
        return RUARunResult(task_result=task_result, trace=tuple(trace), metrics=metrics)

    def _emit(
        self,
        request: TaskRequest,
        state: TaskState,
        *,
        detail: str = "",
        progress: float = 0.0,
        location: str = "",
        attempts: int = 0,
    ) -> None:
        self._events.append(TaskEvent(request.task_id, state, self._clock(), detail))
        if self._feedback is not None:
            self._feedback.publish(
                TaskFeedback(request.task_id, state, round(progress, 3), location, attempts, detail)
            )

    @staticmethod
    def _state_for_tool(tool_name: str) -> TaskState:
        mapping = {
            "nav_goto": TaskState.NAVIGATING,
            "vision_scan": TaskState.OBSERVING,
            "manip_pick": TaskState.MANIPULATING,
            "execute_skill": TaskState.MANIPULATING,
            "list_zones": TaskState.SEARCH_PLANNED,
            "scene_summary": TaskState.PARSED,
            "memory_query": TaskState.PARSED,
            "memory_invalidate": TaskState.RECOVERING,
        }
        return mapping.get(tool_name, TaskState.OBSERVING)
