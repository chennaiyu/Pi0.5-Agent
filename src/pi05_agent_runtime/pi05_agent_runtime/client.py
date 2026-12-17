from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .protocol import (
    RecoveryDistillRequest,
    ResidualFeedbackRequest,
    VLAActionRequest,
    VLAActionResponse,
)


class RemoteRuntimeClient:
    """HTTP/JSON client connecting the local robot controller to a remote GPU VLA server."""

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
        """Reset episode-scoped visual drift reference and policy action queue on the server."""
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

    def push_telemetry_event(
        self,
        *,
        kind: str,
        summary: str,
        payload: dict[str, Any] | None = None,
    ) -> bool:
        """Push a live conformal/RUA event to the server's ``/dashboard`` telemetry feed."""
        body = json.dumps(
            {"kind": kind, "summary": summary, "payload": payload or {}}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/telemetry/event",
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
