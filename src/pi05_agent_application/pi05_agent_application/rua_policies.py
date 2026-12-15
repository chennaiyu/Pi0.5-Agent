from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import uuid4

from pi05_agent_core.domain import (
    AgentCapabilities,
    AgentStep,
    PolicyDecision,
    ReasonCode,
    TargetSpec,
    ToolCall,
    ToolSpec,
)
from pi05_agent_core.ports import GoalParser, RUAPolicyPort


def _new_call(name: str, arguments: Mapping[str, Any]) -> ToolCall:
    return ToolCall(call_id=f"call-{uuid4().hex[:6]}", name=name, arguments=arguments)


class DeterministicRUAPolicy:
    """Offline ReAct policy supporting multi-target goals, memory invalidation, pick, and pick-and-place."""

    _SPLIT_PATTERN = re.compile(r"(?:然后|再|并且|以及|和|,|，|;|\band\b|\bthen\b)", re.IGNORECASE)
    _PICK_HINTS = ("抓", "拿", "取", "pick", "grasp", "grab")
    _PLACE_SPLIT = re.compile(
        r"(?:放到|放回|放在|搬到|移到|送到|place\s+(?:it\s+)?(?:in|on|at)\s+|put\s+(?:it\s+)?(?:in|on|at)\s+)",
        re.IGNORECASE,
    )

    def __init__(self, parser: GoalParser) -> None:
        self._parser = parser
        self._initialized_goal: str | None = None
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

        if self._holding_obs_id is not None and place_zone is not None:
            return self._decide_place_step(target, place_zone)

        if self._need_invalidate_zone is not None:
            stale_zone = self._need_invalidate_zone
            self._need_invalidate_zone = None
            return PolicyDecision(
                thought=f"Object '{target.label}' missing at remembered zone '{stale_zone}'; invalidating stale memory.",
                tool_call=_new_call("memory_invalidate", {"zone": stale_zone, "label": target.label}),
            )

        if self._verified_obs_id is not None and want_pick:
            return self._decide_pick_step(target, capabilities)

        if not self._checked_memory:
            self._checked_memory = True
            return PolicyDecision(
                thought=f"Checking spatial memory for '{target.label}' before exploring.",
                tool_call=_new_call("memory_query", self._target_query_args(target)),
            )

        if not self._zones_queue:
            hint = self._memory_zone or target.location_hint or ""
            return PolicyDecision(
                thought=f"Listing candidate zones (hint='{hint}') for '{target.label}'.",
                tool_call=_new_call("list_zones", {"location_hint": hint} if hint else {}),
            )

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
                tool_call=_new_call("nav_goto", {"zone": next_zone}),
            )

        return PolicyDecision(
            thought=f"At '{next_zone}'; scanning with RGB-D 3D verification for '{target.label}'.",
            tool_call=_new_call("vision_scan", self._target_query_args(target)),
        )

    def _decide_place_step(self, target: TargetSpec, place_zone: str) -> PolicyDecision:
        if self._current_zone is None or place_zone not in self._current_zone.lower():
            return PolicyDecision(
                thought=f"Holding '{target.label}'; navigating to destination '{place_zone}' to place it.",
                tool_call=_new_call("nav_goto", {"zone": place_zone}),
            )
        return PolicyDecision(
            thought=f"Arrived at '{self._current_zone}'; executing 'place' skill.",
            tool_call=_new_call(
                "execute_skill",
                {"skill_name": "place", "arguments": {"target_zone": self._current_zone}},
            ),
        )

    def _decide_pick_step(
        self, target: TargetSpec, capabilities: AgentCapabilities
    ) -> PolicyDecision:
        if not capabilities.manipulation_allowed:
            return PolicyDecision(
                thought="Manipulation requested but disabled by SafetyPolicy.",
                finish=True,
                success=False,
                reason=ReasonCode.CAPABILITY_DISABLED,
                detail="manipulation disabled by safety policy",
            )
        obs_id = self._verified_obs_id or ""
        if "skill:pick" in capabilities.capabilities:
            return PolicyDecision(
                thought=f"Target '{target.label}' verified ({obs_id}); invoking registered 'pick' skill.",
                tool_call=_new_call(
                    "execute_skill",
                    {"skill_name": "pick", "arguments": {"observation_id": obs_id}},
                ),
            )
        return PolicyDecision(
            thought=f"Target '{target.label}' verified ({obs_id}); invoking manip_pick.",
            tool_call=_new_call("manip_pick", {"observation_id": obs_id}),
        )

    @staticmethod
    def _target_query_args(target: TargetSpec) -> dict[str, Any]:
        args: dict[str, Any] = {"label": target.label}
        if "color" in target.attributes:
            args["color"] = target.attributes["color"]
        return args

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
        if not trace or trace[-1].tool_result is None:
            return
        last = trace[-1]
        res = last.tool_result
        if res is None:
            return

        if res.name == "memory_query" and res.success and res.output.get("found"):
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
            self._handle_vision_scan(res.output)
        elif res.name == "manip_pick":
            self._handle_pick_outcome(res.success)
        elif res.name == "execute_skill":
            skill_name = str(res.output.get("skill_name", ""))
            if skill_name == "pick":
                self._handle_pick_outcome(res.success)
            elif res.success and skill_name == "place":
                self._subgoal_idx += 1
                self._reset_subgoal_state()
            elif not res.success:
                self._verified_obs_id = None

    def _handle_vision_scan(self, output: Mapping[str, Any]) -> None:
        loc = str(output.get("location", self._current_zone or ""))
        self._visited_for_subgoal.add(loc)
        if output.get("verified"):
            obs_id = str(output["observation_id"])
            _, want_pick, _ = self._subgoals[self._subgoal_idx]
            if want_pick:
                self._verified_obs_id = obs_id
            else:
                self._subgoal_idx += 1
                self._reset_subgoal_state()
        elif self._memory_zone and loc == self._memory_zone:
            self._need_invalidate_zone = self._memory_zone
            self._memory_zone = None

    def _handle_pick_outcome(self, success: bool) -> None:
        if not success:
            self._verified_obs_id = None
            return
        _, _, place_zone = self._subgoals[self._subgoal_idx]
        if place_zone is not None:
            self._holding_obs_id = self._verified_obs_id
            self._verified_obs_id = None
        else:
            self._subgoal_idx += 1
            self._reset_subgoal_state()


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
            "if an object is missing, and never call manipulation skills when manipulation_allowed is false. "
            f"Current capabilities: {capabilities}. "
            'When finished, respond with JSON: {"success": true/false, "reason": "SUCCESS|TARGET_NOT_FOUND|CAPABILITY_DISABLED", "detail": "..."}.'
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": goal},
        ]
        for step in trace:
            if step.tool_call is None:
                continue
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
        return self._parse_message(data["choices"][0]["message"])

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

        try:
            parsed = json.loads(thought)
            if isinstance(parsed, dict):
                ok = bool(parsed.get("success", False))
                reason_str = str(parsed.get("reason", "SUCCESS" if ok else "TARGET_NOT_FOUND"))
                reason = (
                    ReasonCode(reason_str)
                    if reason_str in ReasonCode._value2member_map_
                    else (ReasonCode.SUCCESS if ok else ReasonCode.TARGET_NOT_FOUND)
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
