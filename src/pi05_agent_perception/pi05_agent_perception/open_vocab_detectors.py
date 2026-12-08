from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from typing import Any
from uuid import uuid4

import numpy as np
import numpy.typing as npt
from pi05_agent_core.domain import TargetObservation, TargetSpec

from .color_vision import (
    BoundingBox,
    CameraFrame,
    FrameDetection,
    FrameDetector,
    backproject_bbox_center,
)


class OpenAICompatibleVLMDetector:
    """Open-vocabulary VLM detector returning semantic detections with grounded 2D bbox + 3D depth."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        timeout_s: float = 10.0,
        max_range_m: float = 4.0,
        fallback: FrameDetector | None = None,
    ) -> None:
        self._base_url = (
            base_url
            or os.environ.get("VLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self._api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
        )
        self._model = model
        self._timeout_s = timeout_s
        self._max_range_m = max_range_m
        self._fallback = fallback

    @property
    def enabled(self) -> bool:
        return bool(self._api_key)

    def detect_with_boxes(
        self, frame: CameraFrame, target: TargetSpec
    ) -> list[FrameDetection]:
        """Detect target semantically with a VLM, project its bbox via depth, or fall back cleanly."""
        if not self._api_key:
            return self._fallback.detect_with_boxes(frame, target) if self._fallback else []

        try:
            raw_detections = self._query_vlm_detections(frame.rgb, target)
            return self._ground_vlm_detections(raw_detections, frame, target)
        except (
            ImportError,
            urllib.error.URLError,
            TimeoutError,
            TypeError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
        ):
            return self._fallback.detect_with_boxes(frame, target) if self._fallback else []

    def verify(
        self,
        rgb: npt.NDArray[np.uint8],
        target: TargetSpec,
    ) -> tuple[bool, float] | None:
        """Legacy helper: return (present, confidence) from VLM, or None if unavailable."""
        if not self._api_key:
            return None
        try:
            detections = self._query_vlm_detections(rgb, target)
            if not detections:
                return False, 0.0
            best_conf = max(
                max(0.0, min(1.0, float(item.get("confidence", 0.0)))) for item in detections
            )
            return best_conf >= 0.5, best_conf
        except (
            ImportError,
            urllib.error.URLError,
            TimeoutError,
            TypeError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
        ):
            return None

    def _query_vlm_detections(
        self, rgb: npt.NDArray[np.uint8], target: TargetSpec
    ) -> list[dict[str, Any]]:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        color_prefix = f"{target.attributes['color']} " if "color" in target.attributes else ""
        query = f"{color_prefix}{target.label}".strip()
        prompt = (
            f"Find any '{query}' in this robot camera image. Do NOT confuse objects with different "
            "shapes (e.g. a flat book is NOT a cup). Reply strict JSON only: "
            '{"detections": [{"label": "<name>", "confidence": 0.0-1.0, '
            '"bbox_norm": [x1, y1, x2, y2]}]} where bbox_norm coordinates are in [0.0, 1.0]. '
            'If not visible, return {"detections": []}.'
        )
        payload = json.dumps(
            {
                "model": self._model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                        ],
                    }
                ],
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
        parsed = json.loads(data["choices"][0]["message"]["content"])
        if not isinstance(parsed, dict):
            raise TypeError("VLM response is not a JSON object")
        raw_list = parsed.get("detections", [])
        if not isinstance(raw_list, list):
            raise TypeError("VLM detections field is not a list")
        return [item for item in raw_list if isinstance(item, dict)]

    def _ground_vlm_detections(
        self,
        raw_detections: list[dict[str, Any]],
        frame: CameraFrame,
        target: TargetSpec,
    ) -> list[FrameDetection]:
        h, w = frame.rgb.shape[:2]
        results: list[FrameDetection] = []
        for item in raw_detections:
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
            bbox_raw = item.get("bbox_norm")
            if not isinstance(bbox_raw, list) or len(bbox_raw) != 4:
                continue
            x1 = max(0, min(w - 1, round(float(bbox_raw[0]) * w)))
            y1 = max(0, min(h - 1, round(float(bbox_raw[1]) * h)))
            x2 = max(x1 + 1, min(w, round(float(bbox_raw[2]) * w)))
            y2 = max(y1 + 1, min(h, round(float(bbox_raw[3]) * h)))
            bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

            projected = backproject_bbox_center(bbox, frame, max_range_m=self._max_range_m)
            if projected is None:
                continue
            world_xyz, depth_m = projected
            obs = TargetObservation(
                observation_id=f"obs-{uuid4().hex[:8]}",
                label=target.label,
                confidence=round(conf, 3),
                frame_id=frame.frame_id,
                x=round(float(world_xyz[0]), 3),
                y=round(float(world_xyz[1]), 3),
                z=round(float(world_xyz[2]), 3),
                source_timestamp=frame.timestamp,
                attributes={
                    "detector": f"vlm:{self._model}",
                    "depth_m": f"{depth_m:.2f}",
                },
            )
            results.append(
                FrameDetection(
                    observation=obs,
                    bbox=bbox,
                    accepted=conf >= 0.5,
                    status_label=f"VLM {target.label} {conf:.2f} ({depth_m:.2f}m)",
                )
            )
        return results


# Backward-compatible alias
OpenAICompatibleVLMVerifier = OpenAICompatibleVLMDetector


class UltralyticsYOLOWorldDetector:
    """Local open-vocabulary neural detector powered by Ultralytics YOLO-World (optional plugin)."""

    def __init__(
        self,
        *,
        model_name: str = "yolov8s-worldv2.pt",
        conf_threshold: float = 0.25,
        max_range_m: float = 4.0,
        fallback: FrameDetector | None = None,
    ) -> None:
        self._model_name = model_name
        self._conf_threshold = conf_threshold
        self._max_range_m = max_range_m
        self._fallback = fallback
        self._model: Any = None
        self._active_query: str | None = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLOWorld
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed. Install with `pip install ultralytics` "
                "or run with --detector rgbd / --detector vlm."
            ) from exc
        self._model = YOLOWorld(self._model_name)
        return self._model

    def detect_with_boxes(
        self, frame: CameraFrame, target: TargetSpec
    ) -> list[FrameDetection]:
        """Run open-vocabulary YOLO-World on RGB frame and back-project 3D world pose via depth."""
        try:
            model = self._ensure_model()
        except RuntimeError:
            if self._fallback is not None:
                return self._fallback.detect_with_boxes(frame, target)
            raise

        color_prefix = f"{target.attributes['color']} " if "color" in target.attributes else ""
        query = f"{color_prefix}{target.label}".strip()
        if query != self._active_query:
            model.set_classes([query])
            self._active_query = query

        preds = model.predict(frame.rgb, conf=self._conf_threshold, verbose=False)
        results: list[FrameDetection] = []
        for pred in preds:
            boxes = getattr(pred, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                bbox = BoundingBox(
                    x1=round(xyxy[0]),
                    y1=round(xyxy[1]),
                    x2=round(xyxy[2]),
                    y2=round(xyxy[3]),
                )
                projected = backproject_bbox_center(bbox, frame, max_range_m=self._max_range_m)
                if projected is None:
                    continue
                world_xyz, depth_m = projected
                obs = TargetObservation(
                    observation_id=f"obs-{uuid4().hex[:8]}",
                    label=target.label,
                    confidence=round(conf, 3),
                    frame_id=frame.frame_id,
                    x=round(float(world_xyz[0]), 3),
                    y=round(float(world_xyz[1]), 3),
                    z=round(float(world_xyz[2]), 3),
                    source_timestamp=frame.timestamp,
                    attributes={
                        "detector": f"yolo_world:{self._model_name}",
                        "query": query,
                        "depth_m": f"{depth_m:.2f}",
                    },
                )
                results.append(
                    FrameDetection(
                        observation=obs,
                        bbox=bbox,
                        accepted=True,
                        status_label=f"YOLO {target.label} {conf:.2f} ({depth_m:.2f}m)",
                    )
                )
        return results
