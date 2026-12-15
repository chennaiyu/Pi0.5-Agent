from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pi05_agent_application.scene_graph import DynamicSceneGraph
from pi05_agent_core.domain import SearchCandidate, SkillOutcome, TargetObservation, TargetSpec
from pi05_agent_perception.color_vision import (
    ColorBlobVisionDetector,
    FrameDetection,
    FrameDetector,
)
from pi05_agent_perception.open_vocab_detectors import OpenAICompatibleVLMDetector
from pi05_agent_perception.temporal_verifier import TemporalConsistencyVerifier

from .mujoco_world import DetectionOverlay, MuJoCoSimWorld

COLOR_VERIFIED = (32, 230, 88)
COLOR_PENDING = (245, 196, 30)
COLOR_REJECTED = (245, 72, 66)


class MuJoCoNavigationAdapter:
    """NavigationPort adapter driving the mobile robot inside MuJoCo."""

    def __init__(self, world: MuJoCoSimWorld) -> None:
        self._world = world
        self.visited: list[str] = []

    def navigate(self, candidate: SearchCandidate, timeout_s: float) -> bool:
        self._world.set_status_text(f"NAV -> {candidate.candidate_id}")
        self.visited.append(candidate.candidate_id)
        return self._world.navigate_to(
            candidate.x,
            candidate.y,
            candidate.yaw,
            timeout_s=min(timeout_s, 30.0),
        )


class MuJoCoVisionAdapter:
    """VisionPort adapter running pluggable detectors, multi-frame verification, and BBox HUD."""

    def __init__(
        self,
        world: MuJoCoSimWorld,
        detector: FrameDetector | None = None,
        *,
        vlm_verifier: OpenAICompatibleVLMDetector | None = None,
        temporal_verifier: TemporalConsistencyVerifier | None = None,
        scan_pan_angles: Sequence[float] = (0.0, -0.35, 0.35),
        min_confidence: float = 0.75,
        min_consistent_frames: int = 2,
    ) -> None:
        self._world = world
        self._detector: FrameDetector = detector or ColorBlobVisionDetector()
        self._vlm = vlm_verifier
        self._verifier = temporal_verifier or TemporalConsistencyVerifier(
            min_consistent_frames=min_consistent_frames,
            min_confidence=min_confidence,
        )
        self._scan_pan_angles = tuple(scan_pan_angles)

    def observe(
        self, target: TargetSpec, timeout_s: float
    ) -> Sequence[TargetObservation]:
        del timeout_s
        self._verifier.reset()
        observations: list[TargetObservation] = []

        for pan in self._scan_pan_angles:
            self._world.clear_overlays()
            self._world.set_status_text(f"OBS {target.label} pan={pan:+.2f}")
            self._world.set_head_pan(pan)

            frame_detections = self._detect_one_frame(target)
            if not frame_detections:
                continue

            observations.extend(det.observation for det in frame_detections)
            decision = self._verifier.update(frame_detections)

            if decision.verified and decision.observation is not None:
                self._publish_verified(decision.observation, decision.bbox, decision.confirmed_frames, pan)
                return (decision.observation,)

            if decision.reason == "awaiting_confirmation":
                self._publish_overlays(
                    frame_detections,
                    color_override=COLOR_PENDING,
                    suffix=f" [{decision.confirmed_frames}/{decision.required_frames}]",
                )
                self._world.set_status_text(
                    f"VERIFY {target.label} {decision.confirmed_frames}/{decision.required_frames}"
                )
                # Take follow-up confirmation frames with a slight head micro-shift
                for step_idx in range(decision.required_frames - decision.confirmed_frames):
                    confirm_pan = pan + (0.05 if step_idx % 2 == 0 else -0.05)
                    self._world.set_head_pan(confirm_pan, settle_steps=18)
                    confirm_detections = self._detect_one_frame(target)
                    observations.extend(det.observation for det in confirm_detections)
                    confirm_decision = self._verifier.update(confirm_detections)
                    if confirm_decision.verified and confirm_decision.observation is not None:
                        self._publish_verified(
                            confirm_decision.observation,
                            confirm_decision.bbox,
                            confirm_decision.confirmed_frames,
                            confirm_pan,
                        )
                        return (confirm_decision.observation,)
                self._world.clear_overlays()
            else:
                # Distractor or low-confidence rejection: show red overlay briefly in video
                self._publish_overlays(frame_detections, color_override=COLOR_REJECTED)
                self._world.set_status_text(f"REJECTED {target.label} (distractor)")
                self._world.set_head_pan(pan, settle_steps=15)

        self._world.clear_overlays()
        return tuple(observations)

    def _detect_one_frame(self, target: TargetSpec) -> list[FrameDetection]:
        frame = self._world.capture_head_frame()
        raw = self._detector.detect_with_boxes(frame, target)
        if self._vlm is None or not self._vlm.enabled:
            return raw

        refined: list[FrameDetection] = []
        for det in raw:
            if not det.accepted:
                refined.append(det)
                continue
            vlm_result = self._vlm.verify(frame.rgb, target)
            if vlm_result is None:
                refined.append(det)
                continue
            present, vlm_conf = vlm_result
            fused_conf = (
                round(0.5 * det.observation.confidence + 0.5 * vlm_conf, 3)
                if present
                else round(vlm_conf * 0.35, 3)
            )
            attrs = dict(det.observation.attributes)
            attrs["vlm_verified"] = str(present).lower()
            obs = TargetObservation(
                observation_id=det.observation.observation_id,
                label=det.observation.label,
                confidence=fused_conf,
                frame_id=det.observation.frame_id,
                x=det.observation.x,
                y=det.observation.y,
                z=det.observation.z,
                source_timestamp=det.observation.source_timestamp,
                attributes=attrs,
            )
            refined.append(
                FrameDetection(
                    observation=obs,
                    bbox=det.bbox,
                    accepted=present and det.accepted,
                    status_label=(
                        f"{obs.label} {fused_conf:.2f} VLM:OK"
                        if present
                        else "REJECTED: VLM"
                    ),
                )
            )
        return refined

    def _publish_verified(
        self,
        obs: TargetObservation,
        bbox: object,
        confirmed_frames: int,
        pan: float,
    ) -> None:
        from pi05_agent_perception.color_vision import BoundingBox

        overlays: list[DetectionOverlay] = []
        if isinstance(bbox, BoundingBox):
            overlays.append(
                DetectionOverlay(
                    bbox=bbox,
                    label=f"VERIFIED {obs.label} {obs.confidence:.2f} ({confirmed_frames}f)",
                    color_rgb=COLOR_VERIFIED,
                    footer_text=f"3D({obs.frame_id}): x={obs.x:.2f} y={obs.y:.2f} z={obs.z:.2f}m",
                )
            )
        self._world.set_overlay_detections(overlays)
        self._world.set_status_text(f"FOUND {obs.label}! ({confirmed_frames}/{self._verifier.required_frames} OK)")
        self._world.capture_verified_snapshot()
        self._world.set_head_pan(pan, settle_steps=20)

    def _publish_overlays(
        self,
        detections: list[FrameDetection],
        *,
        color_override: tuple[int, int, int] | None = None,
        suffix: str = "",
    ) -> None:
        overlays: list[DetectionOverlay] = []
        for det in detections:
            if det.bbox is None:
                continue
            obs = det.observation
            color = color_override or (COLOR_VERIFIED if det.accepted else COLOR_REJECTED)
            label = f"{det.status_label or obs.label}{suffix}"
            footer = f"3D({obs.frame_id}): x={obs.x:.2f} y={obs.y:.2f} z={obs.z:.2f}m"
            overlays.append(
                DetectionOverlay(
                    bbox=det.bbox,
                    label=label,
                    color_rgb=color,
                    footer_text=footer,
                )
            )
        self._world.set_overlay_detections(overlays)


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


DEFAULT_DROP_SPOTS: Mapping[str, tuple[float, float, float]] = {
    "kitchen_table": (2.92, 2.72, 0.79),
    "living_room_table": (2.92, -2.65, 0.79),
    "study_desk": (-2.92, 2.72, 0.79),
    "bedroom_table": (-2.92, -2.65, 0.79),
}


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
