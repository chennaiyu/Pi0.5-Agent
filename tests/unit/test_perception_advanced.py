from datetime import datetime, timedelta, timezone

import numpy as np
from pi05_agent_core.domain import TargetObservation, TargetSpec
from pi05_agent_perception.color_vision import (
    BoundingBox,
    CameraFrame,
    CameraIntrinsics,
    ColorBlobVisionDetector,
    FrameDetection,
)
from pi05_agent_perception.open_vocab_detectors import (
    OpenAICompatibleVLMDetector,
    UltralyticsYOLOWorldDetector,
)
from pi05_agent_perception.temporal_verifier import TemporalConsistencyVerifier


def _make_detection(
    x: float,
    y: float,
    z: float,
    *,
    confidence: float = 0.90,
    at: datetime | None = None,
    accepted: bool = True,
) -> FrameDetection:
    ts = at or datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    obs = TargetObservation("obs-1", "cup", confidence, "map", x, y, z, ts)
    return FrameDetection(observation=obs, bbox=BoundingBox(10, 10, 40, 60), accepted=accepted)


def test_temporal_verifier_requires_two_consistent_frames() -> None:
    now = datetime(2026, 1, 1, 12, 0, 1, tzinfo=timezone.utc)
    verifier = TemporalConsistencyVerifier(min_consistent_frames=2, clock=lambda: now)

    d1 = verifier.update([_make_detection(2.60, 2.40, 0.80, at=now)])
    assert not d1.verified
    assert d1.confirmed_frames == 1
    assert d1.reason == "awaiting_confirmation"

    d2 = verifier.update([_make_detection(2.64, 2.44, 0.78, at=now)])
    assert d2.verified
    assert d2.confirmed_frames == 2
    assert d2.observation is not None
    assert d2.observation.attributes["confirmed_frames"] == "2"
    assert abs(d2.observation.x - 2.62) < 1e-3


def test_temporal_verifier_rejects_spatial_jump_and_stale_frames() -> None:
    now = datetime(2026, 1, 1, 12, 0, 10, tzinfo=timezone.utc)
    verifier = TemporalConsistencyVerifier(
        min_consistent_frames=2,
        max_position_drift_m=0.20,
        max_frame_age_s=3.0,
        clock=lambda: now,
    )

    # Stale frame is ignored
    stale_ts = now - timedelta(seconds=10)
    stale_dec = verifier.update([_make_detection(1.0, 1.0, 0.8, at=stale_ts)])
    assert not stale_dec.verified
    assert stale_dec.confirmed_frames == 0

    # Two fresh detections far apart in 3D space do not fuse
    verifier.update([_make_detection(1.0, 1.0, 0.8, at=now)])
    jumped = verifier.update([_make_detection(3.0, 1.0, 0.8, at=now)])
    assert not jumped.verified
    assert jumped.confirmed_frames == 1


def test_vlm_detector_grounds_bbox_to_3d_coordinates() -> None:
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    depth = np.full((100, 100), 1.5, dtype=np.float32)
    # Camera at origin looking along +X (MuJoCo -Z_cam = +X_world)
    cam_pos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cam_xmat = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    frame = CameraFrame(
        rgb=rgb,
        depth=depth,
        cam_pos=cam_pos,
        cam_xmat=cam_xmat,
        intrinsics=CameraIntrinsics(100, 100, 60.0),
        timestamp=datetime.now(timezone.utc),
    )

    detector = OpenAICompatibleVLMDetector(api_key="dummy")
    detections = detector._ground_vlm_detections(
        [{"label": "cup", "confidence": 0.93, "bbox_norm": [0.4, 0.4, 0.6, 0.6]}],
        frame,
        TargetSpec(label="cup"),
    )
    assert len(detections) == 1
    obs = detections[0].observation
    assert obs.confidence == 0.93
    assert abs(obs.x - 1.5) < 0.05
    assert abs(obs.y - 0.0) < 0.05
    assert abs(obs.z - 1.0) < 0.05


def test_yolo_world_falls_back_cleanly_when_ultralytics_absent() -> None:
    fallback = ColorBlobVisionDetector()
    yolo = UltralyticsYOLOWorldDetector(fallback=fallback)
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    depth = np.ones((40, 40), dtype=np.float32)
    frame = CameraFrame(
        rgb=rgb,
        depth=depth,
        cam_pos=np.zeros(3, dtype=np.float64),
        cam_xmat=np.eye(3, dtype=np.float64),
        intrinsics=CameraIntrinsics(40, 40, 60.0),
        timestamp=datetime.now(timezone.utc),
    )
    # Should not crash when fallback is provided
    assert yolo.detect_with_boxes(frame, TargetSpec(label="cup")) == []
