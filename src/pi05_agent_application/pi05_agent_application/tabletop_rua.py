from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .arx_dynamics import DisturbanceEstimate
from .conformal_arbitrator import ArbitrationDecision, FailureAttribution

_VALID_RECOVERY_SKILLS: frozenset[str] = frozenset(
    {
        "compliant_lift_and_release",
        "backtrack_and_recenter",
        "active_viewpoint_pan",
        "reapproach_pregrasp",
    }
)

_FILLER_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:hey|hi|hello|please|kindly|robot|assistant)\s*,?\s*|"
    r"(?:could|can|would)\s+you\s+(?:please\s+)?|"
    r"(?:i\s+need\s+you\s+to|i\s+want\s+you\s+to|go\s+ahead\s+and|try\s+to|now\s+|carefully\s+|gently\s+|slowly\s+)"
    r")+",
    re.IGNORECASE,
)
_FILLER_SUFFIX_RE = re.compile(
    r"(?:\s*,?\s*(?:please|thanks|thank\s+you|right\s+now|carefully|gently|for\s+me))+[.!?\s]*$",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:,\s*then\s+|\band\s+then\s+|\bafter\s+that\s*,?\s*|\bnext\s*,?\s*|;\s*)",
    re.IGNORECASE,
)
_VERB_SYNONYMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:grab|grasp|fetch|retrieve|lift\s+up|take\s+hold\s+of)\b", re.IGNORECASE),
        "pick up",
    ),
    (re.compile(r"\b(?:deposit|set\s+down|drop\s+off|position)\b", re.IGNORECASE), "place"),
    (re.compile(r"\b(?:put\s+away|stow)\b", re.IGNORECASE), "put"),
    (re.compile(r"\b(?:shut)\b", re.IGNORECASE), "close"),
    (re.compile(r"\b(?:activate|switch\s+on)\b", re.IGNORECASE), "turn on"),
    (re.compile(r"\b(?:deactivate|switch\s+off)\b", re.IGNORECASE), "turn off"),
    (re.compile(r"\b(?:dark|ebony|charcoal)\s+bowl\b", re.IGNORECASE), "black bowl"),
    (re.compile(r"\b(?:dish|platter)\b", re.IGNORECASE), "plate"),
)


def normalize_tabletop_instruction(instruction: str, *, clause_index: int = 0) -> str:
    """Structurally simplify verbose/paraphrased or multi-clause tabletop prompts without oracles.

    Strips conversational wrappers, normalizes common tabletop manipulation verbs/nouns, and
    splits compound long-horizon instructions (e.g. LIBERO-10) into atomic subgoal clauses.
    """
    text = " ".join(instruction.strip().split())
    if not text:
        return ""
    clauses = [c.strip(" ,.;!?") for c in _CLAUSE_SPLIT_RE.split(text) if c.strip(" ,.;!?")]
    chosen = clauses[min(max(0, clause_index), len(clauses) - 1)] if clauses else text
    chosen = _FILLER_PREFIX_RE.sub("", chosen).strip()
    chosen = _FILLER_SUFFIX_RE.sub("", chosen).strip()
    for pattern, replacement in _VERB_SYNONYMS:
        chosen = pattern.sub(replacement, chosen)
    chosen = re.sub(r"\s+", " ", chosen).strip(" ,.;!?")
    return chosen.lower()


@dataclass(frozen=True)
class TabletopToolCall:
    """Single structured tool invocation proposed by a Tabletop RUA policy."""

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    call_id: str = ""


@dataclass(frozen=True)
class TabletopToolResult:
    """Structured output returned by executing one tabletop recovery tool."""

    tool_name: str
    ok: bool
    summary: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    call_id: str = ""


@dataclass(frozen=True)
class TabletopRecoveryContext:
    """Live runtime snapshot provided to System 2 Tabletop VLM-RUA upon conformal interrupt."""

    decision: ArbitrationDecision
    instruction: str
    step_index: int
    attempt_index: int
    ee_pos: tuple[float, float, float]
    gripper_val: float
    arx_estimate: DisturbanceEstimate | None = None
    prev_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    prev_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    has_active_residual: bool = False
    episode_progress_hint: float = 0.0
    agentview_jpeg_b64: str | None = None
    wrist_jpeg_b64: str | None = None


@dataclass(frozen=True)
class TabletopRUARunResult:
    """Aggregate result produced by one bounded multi-turn Tabletop VLM-RUA recovery session."""

    recovered: bool
    correction_delta: tuple[float, ...] | None = None
    correction_scale: tuple[float, ...] | None = None
    updated_instruction: str | None = None
    rollback_residual: bool = False
    executed_skills: tuple[str, ...] = ()
    tool_calls_used: int = 0
    vlm_calls: int = 0
    fallback_used: bool = False
    detail: str = ""
    trace: tuple[TabletopToolResult, ...] = ()


@dataclass
class _MutableRecoveryState:
    """Internal mutable accumulator mutated exclusively by registered tabletop tools."""

    correction_delta: tuple[float, ...] | None = None
    correction_scale: tuple[float, ...] | None = None
    updated_instruction: str | None = None
    rollback_residual: bool = False
    executed_skills: list[str] = field(default_factory=list)
    recovered: bool = False


SkillExecutor = Callable[[str], tuple[bool, str]]


class TabletopRecoveryToolRegistry:
    """Five tabletop-native System 2 tools with OpenAI-compatible JSON schemas."""

    def __init__(
        self,
        *,
        action_dim: int = 7,
        max_bias_norm: float = 0.65,
        scale_bounds: tuple[float, float] = (0.55, 3.5),
        skill_executor: SkillExecutor | None = None,
    ) -> None:
        self._action_dim = max(3, action_dim)
        self._max_bias_norm = max(0.05, max_bias_norm)
        self._scale_min, self._scale_max = scale_bounds
        self._skill_executor = skill_executor

    @staticmethod
    def openai_tool_schemas() -> list[dict[str, Any]]:
        """Return OpenAI Chat Completions tool definitions for multimodal VLM tool calling."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "inspect_failure_state",
                    "description": (
                        "Inspect conformal 4-modality telemetry, ARX dynamics disturbance "
                        "identification, active residual adapter status, and current robot pose."
                    ),
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "distill_dynamics_adapter",
                    "description": (
                        "Commit a bounded feedforward affine correction (counter_bias and/or "
                        "counter_scale) into System 1's ResidualAdapter to cancel persistent "
                        "actuator bias or gain drop without retraining the frozen VLA."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "use_arx_estimate": {
                                "type": "boolean",
                                "description": (
                                    "If true, directly apply the ARX observer's identified "
                                    "counter_bias and counter_scale."
                                ),
                            },
                            "counter_bias": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 3,
                                "maxItems": 3,
                                "description": "Optional explicit 3D Cartesian counter-bias.",
                            },
                            "counter_scale": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 3,
                                "maxItems": 3,
                                "description": "Optional explicit 3D per-axis gain multiplier.",
                            },
                            "reason": {"type": "string"},
                        },
                        "required": ["use_arx_estimate"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "rollback_residual_adapter",
                    "description": (
                        "Trigger Safe Conformal Rollback on System 1's ResidualAdapter when an "
                        "active residual failed to prevent or worsened tracking errors."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"reason": {"type": "string"}},
                        "required": ["reason"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "rewrite_vla_instruction",
                    "description": (
                        "Rewrite a verbose, paraphrased, or long-horizon multi-clause prompt into "
                        "a concise atomic tabletop instruction for the frozen System 1 VLA."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "new_instruction": {
                                "type": "string",
                                "description": "Concise atomic manipulation instruction.",
                            },
                            "reason": {"type": "string"},
                        },
                        "required": ["new_instruction"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "execute_recovery_skill",
                    "description": (
                        "Execute a bounded physical tabletop recovery primitive before handing "
                        "control back to System 1 VLA."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "skill_name": {
                                "type": "string",
                                "enum": sorted(_VALID_RECOVERY_SKILLS),
                            },
                            "reason": {"type": "string"},
                        },
                        "required": ["skill_name"],
                    },
                },
            },
        ]

    def execute(
        self,
        call: TabletopToolCall,
        ctx: TabletopRecoveryContext,
        state: _MutableRecoveryState,
    ) -> TabletopToolResult:
        """Dispatch a single tool call against live recovery context and mutable session state."""
        name = call.name.strip()
        args = call.arguments
        if name == "inspect_failure_state":
            return self._tool_inspect(call, ctx)
        if name == "distill_dynamics_adapter":
            return self._tool_distill(call, args, ctx, state)
        if name == "rollback_residual_adapter":
            return self._tool_rollback(call, args, ctx, state)
        if name == "rewrite_vla_instruction":
            return self._tool_rewrite(call, args, ctx, state)
        if name == "execute_recovery_skill":
            return self._tool_skill(call, args, state)
        return TabletopToolResult(
            tool_name=name,
            ok=False,
            summary=f"Unknown tabletop recovery tool '{name}'",
            payload={"error": "unknown_tool"},
            call_id=call.call_id,
        )

    def _tool_inspect(
        self, call: TabletopToolCall, ctx: TabletopRecoveryContext
    ) -> TabletopToolResult:
        dec = ctx.decision
        nv, na, nr, np_res = dec.normalized_components
        arx_info: dict[str, Any] | None = None
        if ctx.arx_estimate is not None:
            arx_info = {
                "kind": ctx.arx_estimate.kind,
                "counter_bias": list(ctx.arx_estimate.counter_bias),
                "counter_scale": list(ctx.arx_estimate.counter_scale),
                "explained_ratio": ctx.arx_estimate.explained_ratio,
                "innovation_score": ctx.arx_estimate.innovation_score,
            }
        clauses = [
            c.strip(" ,.;!?") for c in _CLAUSE_SPLIT_RE.split(ctx.instruction) if c.strip(" ,.;!?")
        ]
        normalized_candidate = normalize_tabletop_instruction(
            ctx.instruction,
            clause_index=1 if (len(clauses) > 1 and ctx.episode_progress_hint >= 0.45) else 0,
        )
        payload: dict[str, Any] = {
            "step_index": ctx.step_index,
            "attempt_index": ctx.attempt_index,
            "attribution": dec.attribution.value,
            "recommended_recovery": dec.recommended_recovery.value,
            "score": dec.score,
            "threshold": dec.threshold,
            "normalized_components": {
                "visual_drift": nv,
                "action_variance": na,
                "residual_3d": nr,
                "proprio_residual": np_res,
            },
            "ee_pos": [round(v, 4) for v in ctx.ee_pos],
            "gripper_val": round(ctx.gripper_val, 4),
            "instruction": ctx.instruction,
            "clause_count": len(clauses),
            "structural_rewrite_candidate": normalized_candidate,
            "instruction_differs_from_normalized": (
                normalized_candidate != ""
                and normalized_candidate != " ".join(ctx.instruction.strip().lower().split())
            ),
            "has_active_residual": ctx.has_active_residual,
            "prev_bias": list(ctx.prev_bias),
            "prev_scale": list(ctx.prev_scale),
            "arx_estimate": arx_info,
            "cameras_attached": {
                "agentview": ctx.agentview_jpeg_b64 is not None,
                "wrist": ctx.wrist_jpeg_b64 is not None,
            },
        }
        summary = (
            f"attr={dec.attribution.value} score={dec.score:.2f}>{dec.threshold:.2f} "
            f"arx={arx_info['kind'] if arx_info else 'none'} "
            f"active_res={ctx.has_active_residual}"
        )
        return TabletopToolResult(
            tool_name="inspect_failure_state",
            ok=True,
            summary=summary,
            payload=payload,
            call_id=call.call_id,
        )

    def _tool_distill(
        self,
        call: TabletopToolCall,
        args: Mapping[str, Any],
        ctx: TabletopRecoveryContext,
        state: _MutableRecoveryState,
    ) -> TabletopToolResult:
        use_arx = bool(args.get("use_arx_estimate", True))
        raw_bias: Sequence[float] | None = None
        raw_scale: Sequence[float] | None = None

        if use_arx and ctx.arx_estimate is not None:
            raw_bias = ctx.arx_estimate.counter_bias
            raw_scale = ctx.arx_estimate.counter_scale
        else:
            b_arg = args.get("counter_bias")
            s_arg = args.get("counter_scale")
            if isinstance(b_arg, Sequence) and not isinstance(b_arg, (str, bytes)) and len(b_arg) >= 3:
                raw_bias = [float(b_arg[0]), float(b_arg[1]), float(b_arg[2])]
            if isinstance(s_arg, Sequence) and not isinstance(s_arg, (str, bytes)) and len(s_arg) >= 3:
                raw_scale = [float(s_arg[0]), float(s_arg[1]), float(s_arg[2])]

        if raw_bias is None and raw_scale is None:
            return TabletopToolResult(
                tool_name="distill_dynamics_adapter",
                ok=False,
                summary="No ARX estimate or explicit bias/scale available to distill",
                payload={"distilled": False},
                call_id=call.call_id,
            )

        bias3 = [float(raw_bias[i]) for i in range(3)] if raw_bias is not None else [0.0, 0.0, 0.0]
        b_norm = math.sqrt(sum(v * v for v in bias3))
        if b_norm > self._max_bias_norm and b_norm > 1e-9:
            factor = self._max_bias_norm / b_norm
            bias3 = [v * factor for v in bias3]
        bias_full = tuple([round(v, 4) for v in bias3] + [0.0] * (self._action_dim - 3))

        scale3 = (
            [
                round(max(self._scale_min, min(self._scale_max, float(raw_scale[i]))), 4)
                for i in range(3)
            ]
            if raw_scale is not None
            else [1.0, 1.0, 1.0]
        )
        scale_full = tuple(scale3 + [1.0] * (self._action_dim - 3))

        state.correction_delta = bias_full
        state.correction_scale = scale_full
        state.rollback_residual = False
        state.recovered = True

        return TabletopToolResult(
            tool_name="distill_dynamics_adapter",
            ok=True,
            summary=f"Committed affine adapter bias={bias_full[:3]} scale={scale_full[:3]}",
            payload={
                "distilled": True,
                "counter_bias": list(bias_full[:3]),
                "counter_scale": list(scale_full[:3]),
            },
            call_id=call.call_id,
        )

    def _tool_rollback(
        self,
        call: TabletopToolCall,
        args: Mapping[str, Any],
        ctx: TabletopRecoveryContext,
        state: _MutableRecoveryState,
    ) -> TabletopToolResult:
        reason = str(args.get("reason", "residual failed to improve tracking")).strip()
        state.rollback_residual = True
        state.correction_delta = None
        state.correction_scale = None
        state.recovered = True
        return TabletopToolResult(
            tool_name="rollback_residual_adapter",
            ok=True,
            summary=f"Rolled back residual adapter (was_active={ctx.has_active_residual}): {reason}",
            payload={"rolled_back": True, "reason": reason},
            call_id=call.call_id,
        )

    def _tool_rewrite(
        self,
        call: TabletopToolCall,
        args: Mapping[str, Any],
        ctx: TabletopRecoveryContext,
        state: _MutableRecoveryState,
    ) -> TabletopToolResult:
        new_instr = str(args.get("new_instruction", "")).strip()
        new_instr = " ".join(new_instr.split())
        if len(new_instr) < 4:
            return TabletopToolResult(
                tool_name="rewrite_vla_instruction",
                ok=False,
                summary="Rejected empty or overly short rewritten instruction",
                payload={"updated": False},
                call_id=call.call_id,
            )
        state.updated_instruction = new_instr
        state.recovered = True
        return TabletopToolResult(
            tool_name="rewrite_vla_instruction",
            ok=True,
            summary=f"Rewrote instruction '{ctx.instruction}' -> '{new_instr}'",
            payload={"updated": True, "new_instruction": new_instr},
            call_id=call.call_id,
        )

    def _tool_skill(
        self,
        call: TabletopToolCall,
        args: Mapping[str, Any],
        state: _MutableRecoveryState,
    ) -> TabletopToolResult:
        skill_name = str(args.get("skill_name", "")).strip()
        if skill_name not in _VALID_RECOVERY_SKILLS:
            return TabletopToolResult(
                tool_name="execute_recovery_skill",
                ok=False,
                summary=f"Invalid recovery skill '{skill_name}'",
                payload={"executed": False},
                call_id=call.call_id,
            )
        if self._skill_executor is not None:
            ok, detail = self._skill_executor(skill_name)
        else:
            ok, detail = True, f"Simulated physical recovery primitive '{skill_name}'"
        if ok:
            state.executed_skills.append(skill_name)
            state.recovered = True
        return TabletopToolResult(
            tool_name="execute_recovery_skill",
            ok=ok,
            summary=detail,
            payload={"executed": ok, "skill_name": skill_name},
            call_id=call.call_id,
        )


class TabletopRUAPolicy(Protocol):
    """Policy interface proposing next tool calls or finishing the Tabletop RUA recovery loop."""

    def propose(
        self,
        ctx: TabletopRecoveryContext,
        history: Sequence[TabletopToolResult],
        tool_schemas: Sequence[Mapping[str, Any]],
    ) -> tuple[list[TabletopToolCall], str, int, bool]:
        """Return ``(tool_calls, final_message, vlm_calls_delta, fallback_used)``."""


class DeterministicTabletopRUAPolicy:
    """Zero-cost reproducible multi-turn tool-calling policy for ablations and offline fallback."""

    def propose(
        self,
        ctx: TabletopRecoveryContext,
        history: Sequence[TabletopToolResult],
        tool_schemas: Sequence[Mapping[str, Any]],
    ) -> tuple[list[TabletopToolCall], str, int, bool]:
        _ = tool_schemas
        called_names = [item.tool_name for item in history]

        # Turn 1: always inspect live telemetry & ARX state first
        if "inspect_failure_state" not in called_names:
            return (
                [TabletopToolCall(name="inspect_failure_state", call_id="det_1")],
                "",
                0,
                False,
            )

        # Turn 2: decide targeted interventions strictly from inspection output
        if len(called_names) == 1:
            inspect_payload = history[0].payload
            actions: list[TabletopToolCall] = []
            arx = ctx.arx_estimate
            attr = ctx.decision.attribution

            # 1) Check if an active residual adapter failed to prevent a repeated fault -> rollback
            if (
                ctx.has_active_residual
                and ctx.attempt_index >= 1
                and (arx is None or arx.explained_ratio < 0.35)
            ):
                actions.append(
                    TabletopToolCall(
                        name="rollback_residual_adapter",
                        arguments={
                            "reason": (
                                "Active residual did not prevent repeated fault and ARX fit "
                                "is weak; rolling back to nominal frozen VLA."
                            )
                        },
                        call_id="det_rb",
                    )
                )

            # 2) Persistent dynamics shift (additive bias or multiplicative gain/torque drop)
            if arx is not None and arx.kind in {"bias", "gain", "affine"}:
                actions.append(
                    TabletopToolCall(
                        name="distill_dynamics_adapter",
                        arguments={
                            "use_arx_estimate": True,
                            "reason": f"ARX identified {arx.kind} (R2={arx.explained_ratio:.2f})",
                        },
                        call_id="det_distill",
                    )
                )
                return actions, "", 0, False

            # 3) Verbose / paraphrased / long-horizon multi-clause prompt -> structural rewrite
            cand = str(inspect_payload.get("structural_rewrite_candidate", "")).strip()
            differs = bool(inspect_payload.get("instruction_differs_from_normalized", False))
            if differs and cand:
                actions.append(
                    TabletopToolCall(
                        name="rewrite_vla_instruction",
                        arguments={
                            "new_instruction": cand,
                            "reason": (
                                "Simplified verbose/paraphrased or compound prompt to atomic "
                                "tabletop subgoal for frozen VLA."
                            ),
                        },
                        call_id="det_rewrite",
                    )
                )

            # 4) Attribution-routed physical recovery skill
            skill_map = {
                FailureAttribution.CONTACT_OR_PROPRIO_FAULT: "compliant_lift_and_release",
                FailureAttribution.TRAJECTORY_INSTABILITY: "backtrack_and_recenter",
                FailureAttribution.PERCEPTION_SHIFT: "active_viewpoint_pan",
                FailureAttribution.TOPOLOGY_OR_3D_MISMATCH: "reapproach_pregrasp",
            }
            chosen_skill = skill_map.get(attr, "reapproach_pregrasp")
            actions.append(
                TabletopToolCall(
                    name="execute_recovery_skill",
                    arguments={
                        "skill_name": chosen_skill,
                        "reason": f"Attribution={attr.value} without ARX dynamics shift",
                    },
                    call_id="det_skill",
                )
            )
            return actions, "", 0, False

        # Turn 3: summarize executed recovery tools and hand back to System 1
        summary = "; ".join(f"{r.tool_name}:{'ok' if r.ok else 'err'}" for r in history)
        return [], f"Deterministic RUA recovery complete ({summary})", 0, False


class OpenAIMultimodalVLMToolPolicy:
    """OpenAI-compatible multimodal VLM tool-calling policy (e.g. local Qwen2.5-VL-7B via vLLM).

    Sends dual-camera JPEG images (``agentview`` + ``eye_in_hand``) and the 5 tabletop tool JSON
    schemas over HTTP using Python stdlib ``urllib.request``. Falls back cleanly to a deterministic
    policy if the VLM endpoint is unreachable or returns malformed JSON.
    """

    _SYSTEM_PROMPT = (
        "You are System 2 (Tabletop VLM-RUA), a concise robotic failure recovery agent supervising "
        "a frozen System 1 VLA on a Franka Panda tabletop arm. System 1 was interrupted by a "
        "conformal risk monitor. First call inspect_failure_state to read the 4-modality telemetry "
        "and ARX dynamics identification. Then call ONLY the minimal required recovery tools: "
        "distill_dynamics_adapter for ARX-identified bias/gain faults, rollback_residual_adapter "
        "if an active residual made tracking worse, rewrite_vla_instruction if the prompt is "
        "paraphrased/ambiguous or multi-step (look at the images to choose the active atomic "
        "subgoal), and execute_recovery_skill if a physical release/recenter/viewpoint move is "
        "needed. Stop calling tools once recovery actions are committed."
    )

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8095/v1",
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        api_key: str = "EMPTY",
        timeout_sec: float = 30.0,
        temperature: float = 0.0,
        max_tokens: int = 512,
        fallback_policy: TabletopRUAPolicy | None = None,
    ) -> None:
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._api_key = api_key
        self._timeout = timeout_sec
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._fallback = fallback_policy or DeterministicTabletopRUAPolicy()

    def propose(
        self,
        ctx: TabletopRecoveryContext,
        history: Sequence[TabletopToolResult],
        tool_schemas: Sequence[Mapping[str, Any]],
    ) -> tuple[list[TabletopToolCall], str, int, bool]:
        messages = self._build_messages(ctx, history)
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "tools": list(tool_schemas),
            "tool_choice": "auto",
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        req = urllib.request.Request(self._endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw_data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            calls, msg, _, _ = self._fallback.propose(ctx, history, tool_schemas)
            return calls, msg, 0, True

        choices = raw_data.get("choices")
        if not isinstance(choices, list) or not choices:
            calls, msg, _, _ = self._fallback.propose(ctx, history, tool_schemas)
            return calls, msg, 1, True

        message = choices[0].get("message", {})
        if not isinstance(message, dict):
            calls, msg, _, _ = self._fallback.propose(ctx, history, tool_schemas)
            return calls, msg, 1, True

        raw_calls = message.get("tool_calls") or []
        parsed_calls: list[TabletopToolCall] = []
        if isinstance(raw_calls, list):
            for idx, item in enumerate(raw_calls):
                if not isinstance(item, dict):
                    continue
                fn = item.get("function")
                if not isinstance(fn, dict):
                    continue
                fn_name = str(fn.get("name", "")).strip()
                raw_args = fn.get("arguments", "{}")
                parsed_args: dict[str, Any] = {}
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                elif isinstance(raw_args, str) and raw_args.strip():
                    try:
                        loaded = json.loads(raw_args)
                        if isinstance(loaded, dict):
                            parsed_args = loaded
                    except json.JSONDecodeError:
                        parsed_args = {}
                if fn_name:
                    parsed_calls.append(
                        TabletopToolCall(
                            name=fn_name,
                            arguments=parsed_args,
                            call_id=str(item.get("id", f"vlm_{idx}")),
                        )
                    )

        content = str(message.get("content") or "").strip()
        return parsed_calls, content, 1, False

    def _build_messages(
        self,
        ctx: TabletopRecoveryContext,
        history: Sequence[TabletopToolResult],
    ) -> list[dict[str, Any]]:
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Conformal interruption at step {ctx.step_index} (attempt {ctx.attempt_index}). "
                    f"Attribution={ctx.decision.attribution.value}, "
                    f"score={ctx.decision.score:.3f} > threshold={ctx.decision.threshold:.3f}. "
                    f"Active VLA instruction: {ctx.instruction!r}. "
                    "Diagnose and execute minimal tabletop recovery tools."
                ),
            }
        ]
        if ctx.agentview_jpeg_b64:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{ctx.agentview_jpeg_b64}"},
                }
            )
        if ctx.wrist_jpeg_b64:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{ctx.wrist_jpeg_b64}"},
                }
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        for idx, res in enumerate(history):
            cid = res.call_id or f"hist_{idx}"
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": res.tool_name, "arguments": "{}"},
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": res.tool_name,
                    "content": json.dumps(
                        {"ok": res.ok, "summary": res.summary, "payload": dict(res.payload)},
                        ensure_ascii=False,
                    ),
                }
            )
        return messages


class TabletopRUAAgent:
    """Bounded multi-turn Tabletop VLM-RUA orchestrating recovery tools for frozen VLAs."""

    def __init__(
        self,
        *,
        registry: TabletopRecoveryToolRegistry | None = None,
        policy: TabletopRUAPolicy | None = None,
        max_turns: int = 4,
    ) -> None:
        self._registry = registry or TabletopRecoveryToolRegistry()
        self._policy = policy or DeterministicTabletopRUAPolicy()
        self._max_turns = max(1, max_turns)

    def recover(self, ctx: TabletopRecoveryContext) -> TabletopRUARunResult:
        """Run a bounded multi-turn tool-calling recovery episode upon conformal interrupt."""
        state = _MutableRecoveryState()
        history: list[TabletopToolResult] = []
        schemas = self._registry.openai_tool_schemas()
        vlm_calls = 0
        fallback_used = False
        final_detail = ""

        for _ in range(self._max_turns):
            calls, message, vlm_delta, fb = self._policy.propose(ctx, history, schemas)
            vlm_calls += vlm_delta
            fallback_used = fallback_used or fb
            if not calls:
                final_detail = message or "RUA finished recovery loop"
                break
            for call in calls:
                res = self._registry.execute(call, ctx, state)
                history.append(res)

        if not final_detail:
            final_detail = "; ".join(f"{r.tool_name}:{'ok' if r.ok else 'err'}" for r in history)

        return TabletopRUARunResult(
            recovered=state.recovered,
            correction_delta=state.correction_delta,
            correction_scale=state.correction_scale,
            updated_instruction=state.updated_instruction,
            rollback_residual=state.rollback_residual,
            executed_skills=tuple(state.executed_skills),
            tool_calls_used=len(history),
            vlm_calls=vlm_calls,
            fallback_used=fallback_used,
            detail=final_detail,
            trace=tuple(history),
        )
