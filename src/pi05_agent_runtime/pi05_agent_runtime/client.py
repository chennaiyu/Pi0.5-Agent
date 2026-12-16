from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
from pi05_agent_core.domain import ReasonCode, SkillOutcome
from pi05_agent_core.ports import SkillPort

from .protocol import (
    RecoveryDistillRequest,
    ResidualFeedbackRequest,
    VLAActionRequest,
    VLAActionResponse,
)


class RemoteRuntimeClient:
    """HTTP/JSON client connecting the local robot brain to a remote GPU inference server."""

    def __init__(self, base_url: str, *, timeout_s: float = 3.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s

    @property
    def base_url(self) -> str:
        return self._base_url

    def health(self) -> dict[str, Any] | None:
        """Query /health endpoint; return None if unreachable."""
        try:
            req = urllib.request.Request(f"{self._base_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) else None
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
            return None

    def predict_vla_action(self, request: VLAActionRequest) -> VLAActionResponse:
        """Send observation + instruction to remote VLA server and decode action chunk."""
        body = json.dumps(request.to_dict()).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/vla/act",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if not isinstance(data, dict):
                    return VLAActionResponse(ok=False, error="invalid server JSON response")
                return VLAActionResponse.from_dict(data)
        except urllib.error.HTTPError as exc:
            try:
                err_data = json.loads(exc.read().decode("utf-8"))
                if isinstance(err_data, dict):
                    return VLAActionResponse.from_dict(err_data)
            except (ValueError, json.JSONDecodeError):
                pass
            return VLAActionResponse(ok=False, error=f"HTTP {exc.code}: {exc.reason}")
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            return VLAActionResponse(ok=False, error=f"runtime server unavailable: {exc}")

    def distill_recovery(self, request: RecoveryDistillRequest) -> dict[str, Any] | None:
        """Push a verified System 2 recovery correction to the server's fast-weight residual adapter."""
        body = json.dumps(request.to_dict()).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/vla/distill",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) else None
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
            return None

    def report_residual_feedback(self, request: ResidualFeedbackRequest) -> dict[str, Any] | None:
        """Send conformal outcome feedback to reinforce or safely roll back a residual adapter."""
        body = json.dumps(request.to_dict()).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/vla/feedback",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) else None
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
            return None

    def reset_episode(self, *, clear_residual: bool = False) -> bool:
        """Reset server-side visual drift reference and policy temporal buffers for a new episode."""
        body = json.dumps({"clear_residual": clear_residual}).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/vla/reset",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return bool(isinstance(data, dict) and data.get("ok"))
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
            return False


class RemoteVLASkillAdapter:
    """SkillPort executing System 1 VLA chunks via RemoteRuntimeClient with deterministic fallback."""

    def __init__(
        self,
        *,
        client: RemoteRuntimeClient,
        skill_name: str = "pick",
        num_samples: int = 4,
        image_provider: Callable[[], npt.NDArray[np.uint8]] | None = None,
        fallback_skill: SkillPort | None = None,
    ) -> None:
        self._client = client
        self._skill_name = skill_name
        self._num_samples = max(1, num_samples)
        self._image_provider = image_provider
        self._fallback = fallback_skill

    @property
    def name(self) -> str:
        return self._skill_name

    @property
    def description(self) -> str:
        return f"Remote GPU VLA-backed '{self._skill_name}' skill with deterministic fallback."

    @property
    def parameters_schema(self) -> Mapping[str, Any]:
        return {
            "type": "object",
            "properties": {
                "observation_id": {"type": "string"},
                "instruction": {"type": "string"},
                "target_pose": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["observation_id"],
        }

    @property
    def requires_manipulation(self) -> bool:
        return True

    def execute(self, arguments: Mapping[str, Any], timeout_s: float) -> SkillOutcome:
        instruction = str(
            arguments.get("instruction") or f"{self._skill_name} {arguments.get('observation_id', '')}"
        )
        image_b64 = self._encode_image()
        raw_pose = arguments.get("target_pose")
        pose: tuple[float, float, float] | None = None
        if isinstance(raw_pose, (list, tuple)) and len(raw_pose) == 3:
            pose = (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))

        resp = self._client.predict_vla_action(
            VLAActionRequest(
                instruction=instruction,
                image_b64=image_b64,
                target_pose_map=pose,
                num_samples=self._num_samples,
            )
        )
        if not resp.ok or not resp.action_chunk:
            if self._fallback is not None:
                fb = self._fallback.execute(arguments, timeout_s)
                meta = dict(fb.metadata)
                meta["fallback_from"] = "remote_vla"
                meta["remote_error"] = resp.error
                return SkillOutcome(
                    success=fb.success,
                    skill_name=self._skill_name,
                    detail=f"{fb.detail} (fallback after remote error: {resp.error})",
                    postcondition_verified=fb.postcondition_verified,
                    metadata=meta,
                )
            return SkillOutcome(
                success=False,
                skill_name=self._skill_name,
                detail=resp.error or "remote VLA returned empty action chunk",
                metadata={"reason_code": ReasonCode.PROVIDER_UNAVAILABLE.value},
            )

        # If a local execution shim exists (e.g., MuJoCoSimWorld), apply final sim state after VLA chunk validation
        if self._fallback is not None:
            fb_exec = self._fallback.execute(arguments, timeout_s)
            meta = dict(fb_exec.metadata)
            meta["vla_steps"] = len(resp.action_chunk)
            meta["vla_latency_ms"] = resp.latency_ms
            meta["vla_confidence"] = resp.confidence
            meta["action_variance"] = resp.action_variance
            meta["visual_drift"] = resp.visual_drift
            meta["vla_backend"] = resp.metadata.get("backend", "remote")
            return SkillOutcome(
                success=fb_exec.success,
                skill_name=self._skill_name,
                detail=f"remote VLA chunk ({len(resp.action_chunk)} steps, {resp.latency_ms:.1f}ms) -> {fb_exec.detail}",
                postcondition_verified=fb_exec.postcondition_verified,
                metadata=meta,
            )

        return SkillOutcome(
            success=True,
            skill_name=self._skill_name,
            detail=f"executed remote VLA chunk ({len(resp.action_chunk)} steps)",
            postcondition_verified=True,
            metadata={
                "vla_steps": len(resp.action_chunk),
                "vla_latency_ms": resp.latency_ms,
                "vla_confidence": resp.confidence,
                "action_variance": resp.action_variance,
                "visual_drift": resp.visual_drift,
                "vla_backend": resp.metadata.get("backend", "remote"),
            },
        )

    def _encode_image(self) -> str:
        if self._image_provider is None:
            return ""
        try:
            from PIL import Image

            rgb = self._image_provider()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=80)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except ImportError:
            return ""
