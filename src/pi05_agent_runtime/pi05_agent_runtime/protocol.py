from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelMetadata:
    """Metadata describing the loaded inference model on the runtime server."""

    backend: str
    model_name: str
    device: str = "cpu"
    action_horizon: int = 8
    action_dim: int = 7
    version: str = "0.3.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model_name": self.model_name,
            "device": self.device,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "version": self.version,
        }


@dataclass(frozen=True)
class VLAActionRequest:
    """Client-to-Server request for System 1 VLA action-chunk + uncertainty prediction."""

    instruction: str
    image_b64: str = ""
    wrist_image_b64: str = ""
    proprioception: tuple[float, ...] = ()
    target_pose_map: tuple[float, float, float] | None = None
    num_samples: int = 1
    seed: int | None = None
    context_embedding: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "image_b64": self.image_b64,
            "wrist_image_b64": self.wrist_image_b64,
            "proprioception": list(self.proprioception),
            "target_pose_map": list(self.target_pose_map) if self.target_pose_map else None,
            "num_samples": self.num_samples,
            "seed": self.seed,
            "context_embedding": list(self.context_embedding),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VLAActionRequest:
        raw_prop = data.get("proprioception") or []
        raw_pose = data.get("target_pose_map")
        pose: tuple[float, float, float] | None = None
        if isinstance(raw_pose, Sequence) and len(raw_pose) == 3:
            pose = (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))
        raw_seed = data.get("seed")
        raw_emb = data.get("context_embedding") or []
        return cls(
            instruction=str(data.get("instruction", "")),
            image_b64=str(data.get("image_b64", "")),
            wrist_image_b64=str(data.get("wrist_image_b64", "")),
            proprioception=tuple(float(v) for v in raw_prop),
            target_pose_map=pose,
            num_samples=max(1, int(data.get("num_samples", 1))),
            seed=int(raw_seed) if raw_seed is not None else None,
            context_embedding=tuple(float(v) for v in raw_emb),
        )


@dataclass(frozen=True)
class VLAActionResponse:
    """Server-to-Client response carrying action chunk, uncertainty telemetry, and timing."""

    ok: bool
    action_chunk: tuple[tuple[float, ...], ...] = ()
    confidence: float = 0.0
    action_variance: float = 0.0
    visual_drift: float = 0.0
    latency_ms: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action_chunk": [list(step) for step in self.action_chunk],
            "confidence": self.confidence,
            "action_variance": self.action_variance,
            "visual_drift": self.visual_drift,
            "latency_ms": self.latency_ms,
            "metadata": dict(self.metadata),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VLAActionResponse:
        raw_chunk = data.get("action_chunk") or []
        chunk = tuple(tuple(float(x) for x in row) for row in raw_chunk if isinstance(row, Sequence))
        raw_meta = data.get("metadata")
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        return cls(
            ok=bool(data.get("ok", False)),
            action_chunk=chunk,
            confidence=float(data.get("confidence", 0.0)),
            action_variance=float(data.get("action_variance", 0.0)),
            visual_drift=float(data.get("visual_drift", 0.0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            metadata=meta,
            error=str(data.get("error", "")),
        )


@dataclass(frozen=True)
class RecoveryDistillRequest:
    """System 2 -> System 1 distillation payload carrying verified affine recovery parameters."""

    context_key: str
    feature: tuple[float, ...]
    action_delta: tuple[float, ...]
    context_embedding: tuple[float, ...] = ()
    action_scale: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_key": self.context_key,
            "feature": list(self.feature),
            "action_delta": list(self.action_delta),
            "context_embedding": list(self.context_embedding),
            "action_scale": list(self.action_scale),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecoveryDistillRequest:
        raw_feat = data.get("feature") or []
        raw_delta = data.get("action_delta") or []
        raw_emb = data.get("context_embedding") or []
        raw_scale = data.get("action_scale") or []
        return cls(
            context_key=str(data.get("context_key", "default")),
            feature=tuple(float(v) for v in raw_feat),
            action_delta=tuple(float(v) for v in raw_delta),
            context_embedding=tuple(float(v) for v in raw_emb),
            action_scale=tuple(float(v) for v in raw_scale),
        )


@dataclass(frozen=True)
class ResidualFeedbackRequest:
    """Conformal feedback payload rewarding beneficial residuals or rolling back harmful ones."""

    context_key: str
    improved: bool
    context_embedding: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_key": self.context_key,
            "improved": self.improved,
            "context_embedding": list(self.context_embedding),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResidualFeedbackRequest:
        raw_emb = data.get("context_embedding") or []
        return cls(
            context_key=str(data.get("context_key", "default")),
            improved=bool(data.get("improved", False)),
            context_embedding=tuple(float(v) for v in raw_emb),
        )
