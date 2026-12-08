from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from uuid import uuid4

import numpy as np
import numpy.typing as npt
from pi05_agent_core.domain import TargetObservation, TargetSpec


@dataclass(frozen=True)
class BoundingBox:
    """2D pixel bounding box (inclusive-exclusive image coordinates)."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


@dataclass(frozen=True)
class FrameDetection:
    """Detection result pairing a domain TargetObservation with optional 2D bbox and review status."""

    observation: TargetObservation
    bbox: BoundingBox | None = None
    accepted: bool = True
    status_label: str = ""


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for RGB-D back-projection."""

    width: int
    height: int
    fovy_deg: float

    @property
    def fy(self) -> float:
        return (self.height / 2.0) / math.tan(math.radians(self.fovy_deg) / 2.0)

    @property
    def fx(self) -> float:
        return self.fy

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0


@dataclass(frozen=True)
class CameraFrame:
    """Timestamped RGB-D observation and camera pose in world coordinates."""

    rgb: npt.NDArray[np.uint8]
    depth: npt.NDArray[np.float32]
    cam_pos: npt.NDArray[np.float64]
    cam_xmat: npt.NDArray[np.float64]
    intrinsics: CameraIntrinsics
    timestamp: datetime
    frame_id: str = "map"


class FrameDetector(Protocol):
    """Pluggable single-frame detector returning observations with 2D bounding boxes."""

    def detect_with_boxes(
        self, frame: CameraFrame, target: TargetSpec
    ) -> list[FrameDetection]: ...


@dataclass(frozen=True)
class ColorProfile:
    """HSV color bounds in [0, 1] scale."""

    hue_ranges: tuple[tuple[float, float], ...]
    min_saturation: float = 0.45
    min_value: float = 0.25


@dataclass(frozen=True)
class ShapePrior:
    """3D world-frame geometric bounds (meters) used to reject same-color distractors."""

    min_height_m: float
    max_height_m: float
    min_aspect_ratio: float
    max_aspect_ratio: float


DEFAULT_COLOR_PROFILES: Mapping[str, ColorProfile] = {
    "red": ColorProfile(hue_ranges=((0.0, 0.045), (0.955, 1.0)), min_saturation=0.55, min_value=0.25),
    "orange": ColorProfile(hue_ranges=((0.045, 0.11),), min_saturation=0.55, min_value=0.35),
    "yellow": ColorProfile(hue_ranges=((0.11, 0.20),), min_saturation=0.50, min_value=0.40),
    "green": ColorProfile(hue_ranges=((0.24, 0.44),), min_saturation=0.45, min_value=0.25),
    "blue": ColorProfile(hue_ranges=((0.55, 0.72),), min_saturation=0.50, min_value=0.25),
}

DEFAULT_OBJECT_COLORS: Mapping[str, str] = {
    "cup": "red",
    "bottle": "blue",
    "apple": "green",
    "box": "yellow",
    "book": "red",
}

DEFAULT_SHAPE_PRIORS: Mapping[str, ShapePrior] = {
    "cup": ShapePrior(min_height_m=0.10, max_height_m=0.24, min_aspect_ratio=0.72, max_aspect_ratio=2.20),
    "bottle": ShapePrior(min_height_m=0.18, max_height_m=0.34, min_aspect_ratio=1.35, max_aspect_ratio=3.50),
    "apple": ShapePrior(min_height_m=0.09, max_height_m=0.21, min_aspect_ratio=0.60, max_aspect_ratio=1.45),
    "box": ShapePrior(min_height_m=0.11, max_height_m=0.25, min_aspect_ratio=0.55, max_aspect_ratio=1.40),
    "book": ShapePrior(min_height_m=0.01, max_height_m=0.09, min_aspect_ratio=0.04, max_aspect_ratio=0.52),
}


def backproject_mujoco_pixels(
    us: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    depths: npt.NDArray[np.float64],
    frame: CameraFrame,
) -> npt.NDArray[np.float64]:
    """Back-project arrays of (u, v, depth) pixels from MuJoCo camera frame into world coordinates."""
    intr = frame.intrinsics
    x_cam = (us - intr.cx) * depths / intr.fx
    y_cam = -(vs - intr.cy) * depths / intr.fy
    z_cam = -depths
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
    rot = frame.cam_xmat.reshape(3, 3)
    world_pts: npt.NDArray[np.float64] = frame.cam_pos[None, :] + pts_cam @ rot.T
    return world_pts


def backproject_bbox_center(
    bbox: BoundingBox,
    frame: CameraFrame,
    *,
    max_range_m: float = 4.0,
) -> tuple[npt.NDArray[np.float64], float] | None:
    """Estimate 3D world position and median depth for a 2D bounding box using its inner region."""
    h, w = frame.depth.shape
    x1 = max(0, min(w - 1, bbox.x1))
    x2 = max(x1 + 1, min(w, bbox.x2))
    y1 = max(0, min(h - 1, bbox.y1))
    y2 = max(y1 + 1, min(h, bbox.y2))

    # Sample inner 60% of the box to avoid background edge leakage
    pad_x = int((x2 - x1) * 0.2)
    pad_y = int((y2 - y1) * 0.2)
    ix1, ix2 = x1 + pad_x, max(x1 + pad_x + 1, x2 - pad_x)
    iy1, iy2 = y1 + pad_y, max(y1 + pad_y + 1, y2 - pad_y)

    patch = frame.depth[iy1:iy2, ix1:ix2]
    valid = (patch > 0.12) & (patch <= max_range_m) & np.isfinite(patch)
    if not np.any(valid):
        return None

    depth_m = float(np.median(patch[valid]))
    u, v = bbox.center
    pts = backproject_mujoco_pixels(
        np.array([u], dtype=np.float64),
        np.array([v], dtype=np.float64),
        np.array([depth_m], dtype=np.float64),
        frame,
    )
    return pts[0], depth_m


class ColorBlobVisionDetector:
    """RGB-D detector combining HSV segmentation with 3D point-cloud shape verification."""

    def __init__(
        self,
        *,
        color_profiles: Mapping[str, ColorProfile] = DEFAULT_COLOR_PROFILES,
        object_default_colors: Mapping[str, str] = DEFAULT_OBJECT_COLORS,
        shape_priors: Mapping[str, ShapePrior] = DEFAULT_SHAPE_PRIORS,
        enable_shape_filter: bool = True,
        min_pixels: int = 70,
        max_range_m: float = 3.2,
    ) -> None:
        self._color_profiles = color_profiles
        self._object_default_colors = object_default_colors
        self._shape_priors = shape_priors
        self._enable_shape_filter = enable_shape_filter
        self._min_pixels = min_pixels
        self._max_range_m = max_range_m

    def detect(
        self,
        frame: CameraFrame,
        target: TargetSpec,
    ) -> list[TargetObservation]:
        """Detect target and return domain TargetObservations (legacy API)."""
        return [det.observation for det in self.detect_with_boxes(frame, target)]

    def detect_with_boxes(
        self,
        frame: CameraFrame,
        target: TargetSpec,
    ) -> list[FrameDetection]:
        """Detect target in RGB-D frame, verify 3D point-cloud shape, and return 2D bbox + 3D pose."""
        desired_color = target.attributes.get("color") or self._object_default_colors.get(
            target.label.lower()
        )
        if desired_color is None:
            return []
        profile = self._color_profiles.get(desired_color.lower())
        if profile is None:
            return []

        mask = self._color_mask(frame.rgb, profile)
        valid_depth = (
            (frame.depth > 0.12) & (frame.depth <= self._max_range_m) & np.isfinite(frame.depth)
        )
        combined = mask & valid_depth
        ys, xs = np.nonzero(combined)
        pixel_count = int(ys.size)
        if pixel_count < self._min_pixels:
            return []

        bbox = BoundingBox(
            x1=int(np.min(xs)),
            y1=int(np.min(ys)),
            x2=int(np.max(xs)) + 1,
            y2=int(np.max(ys)) + 1,
        )

        # Back-project all masked pixels to compute 3D centroid and physical dimensions
        pts_world = backproject_mujoco_pixels(
            xs.astype(np.float64),
            ys.astype(np.float64),
            frame.depth[ys, xs].astype(np.float64),
            frame,
        )
        world_xyz = np.median(pts_world, axis=0)
        z_depth = float(np.median(frame.depth[ys, xs]))

        # Robust 3D extent using 5th-95th percentiles to suppress edge outliers
        height_m = float(np.percentile(pts_world[:, 2], 95) - np.percentile(pts_world[:, 2], 5))
        span_x = float(np.percentile(pts_world[:, 0], 95) - np.percentile(pts_world[:, 0], 5))
        span_y = float(np.percentile(pts_world[:, 1], 95) - np.percentile(pts_world[:, 1], 5))
        width_m = max(span_x, span_y, 0.02)
        aspect_ratio = height_m / width_m

        area_score = min(1.0, pixel_count / float(self._min_pixels * 6))
        dist_score = max(0.0, min(1.0, 1.0 - (z_depth - 0.5) / self._max_range_m))
        confidence = round(min(0.99, 0.55 + 0.30 * area_score + 0.14 * dist_score), 3)

        accepted = True
        reject_reason = ""
        prior = self._shape_priors.get(target.label.lower()) if self._enable_shape_filter else None
        if prior is not None:
            height_ok = prior.min_height_m <= height_m <= prior.max_height_m
            aspect_ok = prior.min_aspect_ratio <= aspect_ratio <= prior.max_aspect_ratio
            if not (height_ok and aspect_ok):
                accepted = False
                reject_reason = "shape_mismatch"
                confidence = round(min(confidence * 0.30, 0.29), 3)

        attrs: dict[str, str] = {
            "color": desired_color.lower(),
            "pixels": str(pixel_count),
            "depth_m": f"{z_depth:.2f}",
            "height_m": f"{height_m:.3f}",
            "aspect": f"{aspect_ratio:.2f}",
            "detector": "rgbd_3d_shape" if self._enable_shape_filter else "rgbd_color_blob",
        }
        if reject_reason:
            attrs["rejected_reason"] = reject_reason

        obs = TargetObservation(
            observation_id=f"obs-{uuid4().hex[:8]}",
            label=target.label,
            confidence=confidence,
            frame_id=frame.frame_id,
            x=round(float(world_xyz[0]), 3),
            y=round(float(world_xyz[1]), 3),
            z=round(float(world_xyz[2]), 3),
            source_timestamp=frame.timestamp,
            attributes=attrs,
        )
        status = (
            f"{target.label} {confidence:.2f} ({z_depth:.2f}m)"
            if accepted
            else f"REJECTED: shape (h={height_m:.2f}m)"
        )
        return [FrameDetection(observation=obs, bbox=bbox, accepted=accepted, status_label=status)]

    @staticmethod
    def _color_mask(
        rgb: npt.NDArray[np.uint8], profile: ColorProfile
    ) -> npt.NDArray[np.bool_]:
        rgb_f = rgb.astype(np.float32) / 255.0
        r = rgb_f[:, :, 0]
        g = rgb_f[:, :, 1]
        b = rgb_f[:, :, 2]

        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin

        hue = np.zeros_like(cmax)
        nonzero = delta > 1e-6
        r_max = nonzero & (cmax == r)
        g_max = nonzero & (cmax == g) & ~r_max
        b_max = nonzero & ~r_max & ~g_max

        hue[r_max] = (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0) / 6.0
        hue[g_max] = (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0) / 6.0
        hue[b_max] = (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0) / 6.0

        sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
        val = cmax

        hue_mask = np.zeros_like(nonzero, dtype=np.bool_)
        for low, high in profile.hue_ranges:
            hue_mask |= (hue >= low) & (hue <= high)
        result: npt.NDArray[np.bool_] = np.asarray(
            hue_mask & (sat >= profile.min_saturation) & (val >= profile.min_value),
            dtype=np.bool_,
        )
        return result
