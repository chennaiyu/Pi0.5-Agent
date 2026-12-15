from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt
from pi05_agent_perception.color_vision import BoundingBox, CameraFrame, CameraIntrinsics


@dataclass(frozen=True)
class DetectionOverlay:
    """Visual overlay drawn onto the robot head-camera panel."""

    bbox: BoundingBox
    label: str
    color_rgb: tuple[int, int, int] = (32, 230, 88)
    footer_text: str = ""


def default_scene_path() -> Path:
    """Return the path to the bundled apartment MuJoCo XML scene."""
    return Path(__file__).resolve().parent / "assets" / "apartment_scene.xml"


class MuJoCoSimWorld:
    """Manages MuJoCo physics stepping, robot base/head motion, RGB-D rendering, and video capture."""

    def __init__(
        self,
        scene_path: str | Path | None = None,
        *,
        image_width: int = 320,
        image_height: int = 240,
        world_frame: str = "map",
        max_linear_speed_mps: float = 0.85,
        max_angular_speed_rps: float = 1.6,
        record_frames: bool = False,
        enable_viewer: bool = False,
    ) -> None:
        self._scene_path = Path(scene_path) if scene_path else default_scene_path()
        self.model = mujoco.MjModel.from_xml_path(str(self._scene_path))
        self.data = mujoco.MjData(self.model)
        self._world_frame = world_frame
        self._image_width = image_width
        self._image_height = image_height
        self._max_linear_speed = max_linear_speed_mps
        self._max_angular_speed = max_angular_speed_rps
        self._record_frames = record_frames
        self._recorded_frames: list[npt.NDArray[np.uint8]] = []
        self._status_text = "INIT"
        self._overlays: tuple[DetectionOverlay, ...] = ()
        self._last_verified_frame: npt.NDArray[np.uint8] | None = None
        self._held_body_id: int | None = None
        self._held_body_name: str | None = None
        self._initial_body_pos = self.model.body_pos.copy()
        self._step_counter = 0

        self._head_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
        self._birdseye_cam_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, "birdseye_cam"
        )
        if self._head_cam_id < 0:
            raise RuntimeError("Camera 'head_cam' not found in MuJoCo scene")

        self._fovy_deg = float(self.model.cam_fovy[self._head_cam_id])
        self._intrinsics = CameraIntrinsics(
            width=image_width,
            height=image_height,
            fovy_deg=self._fovy_deg,
        )

        self._rgb_renderer = mujoco.Renderer(self.model, height=image_height, width=image_width)
        self._depth_renderer = mujoco.Renderer(self.model, height=image_height, width=image_width)
        self._depth_renderer.enable_depth_rendering()

        self._viewer: Any = None
        if enable_viewer:
            from mujoco import viewer as mujoco_viewer

            self._viewer = mujoco_viewer.launch_passive(self.model, self.data)

        self.reset()

    def reset(self) -> None:
        """Reset simulation state to initial pose."""
        self.model.body_pos[:] = self._initial_body_pos
        self._held_body_id = None
        self._held_body_name = None
        mujoco.mj_resetData(self.model, self.data)
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._overlays = ()
        self._last_verified_frame = None
        self._step_counter = 0

    def close(self) -> None:
        """Release offscreen renderers and passive viewer."""
        self._rgb_renderer.close()
        self._depth_renderer.close()
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    @property
    def recorded_frames(self) -> list[npt.NDArray[np.uint8]]:
        return self._recorded_frames

    @property
    def last_verified_frame(self) -> npt.NDArray[np.uint8] | None:
        return self._last_verified_frame

    def set_status_text(self, text: str) -> None:
        self._status_text = text

    def set_overlay_detections(self, overlays: Sequence[DetectionOverlay]) -> None:
        """Set bounding boxes and labels rendered onto the robot head-camera panel."""
        self._overlays = tuple(overlays)

    def clear_overlays(self) -> None:
        self._overlays = ()

    def capture_verified_snapshot(self) -> npt.NDArray[np.uint8]:
        """Render and cache the annotated side-by-side frame at the moment of target verification."""
        frame = self.render_side_by_side()
        self._last_verified_frame = frame
        return frame

    def get_robot_pose(self) -> tuple[float, float, float]:
        """Return current (x, y, yaw) of the mobile base in world frame."""
        return (
            float(self.data.qpos[0]),
            float(self.data.qpos[1]),
            float(self.data.qpos[2]),
        )

    def navigate_to(
        self,
        target_x: float,
        target_y: float,
        target_yaw: float,
        *,
        timeout_s: float = 30.0,
        position_tol_m: float = 0.12,
        yaw_tol_rad: float = 0.12,
    ) -> bool:
        """Drive the robot smoothly through intermediate corridor waypoints to target pose."""
        self.clear_overlays()
        cur_x, cur_y, _ = self.get_robot_pose()
        waypoints = self._plan_corridor_path(cur_x, cur_y, target_x, target_y, target_yaw)

        dt = float(self.model.opt.timestep)
        elapsed = 0.0
        self.data.ctrl[3] = 0.0  # Center head while driving
        ref_x, ref_y, ref_yaw = self.get_robot_pose()

        for idx, (wx, wy, wyaw) in enumerate(waypoints):
            is_final = idx == len(waypoints) - 1
            while elapsed < timeout_s:
                rx, ry, ryaw = self.get_robot_pose()
                dx = wx - rx
                dy = wy - ry
                dist = math.hypot(dx, dy)

                if dist > position_tol_m:
                    desired_heading = math.atan2(dy, dx)
                    yaw_err = self._wrap_angle(desired_heading - ryaw)
                    ref_dx = wx - ref_x
                    ref_dy = wy - ref_y
                    ref_dist = math.hypot(ref_dx, ref_dy)
                    speed_scale = max(0.35, math.cos(min(abs(yaw_err), math.pi / 2.0)))
                    step_dist = min(ref_dist, self._max_linear_speed * speed_scale * dt)
                    if ref_dist > 1e-6:
                        cand_x = ref_x + (ref_dx / ref_dist) * step_dist
                        cand_y = ref_y + (ref_dy / ref_dist) * step_dist
                        lead = math.hypot(cand_x - rx, cand_y - ry)
                        if lead <= 0.35:
                            ref_x, ref_y = cand_x, cand_y
                    ref_yaw_err = self._wrap_angle(desired_heading - ref_yaw)
                    ref_yaw += self._clamp(
                        ref_yaw_err,
                        -self._max_angular_speed * dt,
                        self._max_angular_speed * dt,
                    )
                else:
                    if not is_final:
                        break
                    ref_x, ref_y = wx, wy
                    yaw_err = self._wrap_angle(wyaw - ryaw)
                    if abs(yaw_err) <= yaw_tol_rad:
                        return True
                    ref_yaw_err = self._wrap_angle(wyaw - ref_yaw)
                    ref_yaw += self._clamp(
                        ref_yaw_err,
                        -self._max_angular_speed * dt,
                        self._max_angular_speed * dt,
                    )

                self.data.ctrl[0] = ref_x
                self.data.ctrl[1] = ref_y
                self.data.ctrl[2] = ref_yaw
                self._step_physics()
                elapsed += dt

                if is_final:
                    rx2, ry2, ryaw2 = self.get_robot_pose()
                    if (
                        math.hypot(target_x - rx2, target_y - ry2) <= position_tol_m
                        and abs(self._wrap_angle(target_yaw - ryaw2)) <= yaw_tol_rad
                    ):
                        return True
        return False

    def set_head_pan(self, pan_rad: float, settle_steps: int = 35) -> None:
        """Rotate sensor head to pan_rad and let physics settle."""
        clamped = self._clamp(pan_rad, -0.85, 0.85)
        self.data.ctrl[3] = clamped
        for _ in range(settle_steps):
            self._step_physics()

    def capture_head_frame(self) -> CameraFrame:
        """Render an RGB-D frame from head_cam with exact camera pose and timestamp."""
        mujoco.mj_forward(self.model, self.data)
        self._rgb_renderer.update_scene(self.data, camera="head_cam")
        rgb = self._rgb_renderer.render().copy()

        self._depth_renderer.update_scene(self.data, camera="head_cam")
        depth = self._depth_renderer.render().copy()

        cam_pos = self.data.cam_xpos[self._head_cam_id].copy()
        cam_xmat = self.data.cam_xmat[self._head_cam_id].copy()
        return CameraFrame(
            rgb=rgb,
            depth=depth,
            cam_pos=cam_pos,
            cam_xmat=cam_xmat,
            intrinsics=self._intrinsics,
            timestamp=datetime.now(timezone.utc),
            frame_id=self._world_frame,
        )

    def render_side_by_side(self) -> npt.NDArray[np.uint8]:
        """Render bird's-eye overview and annotated robot head camera side by side."""
        mujoco.mj_forward(self.model, self.data)
        self._rgb_renderer.update_scene(self.data, camera="birdseye_cam")
        overview = self._rgb_renderer.render().copy()

        self._rgb_renderer.update_scene(self.data, camera="head_cam")
        ego = self._rgb_renderer.render().copy()
        ego_annotated = self._draw_detections(ego, self._overlays)

        combined = np.concatenate([overview, ego_annotated], axis=1)
        return self._draw_hud(combined, self._status_text)

    def save_video(self, output_path: str | Path, fps: int = 20) -> Path:
        """Write recorded frames to MP4 (or GIF) video."""
        import imageio.v2 as imageio

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self._recorded_frames:
            self._recorded_frames.append(self.render_side_by_side())
        frames: list[Any] = list(self._recorded_frames)
        imageio.mimsave(str(path), frames, fps=fps)
        return path

    def save_snapshot(self, output_path: str | Path) -> Path:
        """Save the latest verified annotated frame (or current frame) as PNG."""
        import imageio.v2 as imageio

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        img = (
            self._last_verified_frame
            if self._last_verified_frame is not None
            else self.render_side_by_side()
        )
        imageio.imwrite(str(path), img)
        return path

    @property
    def held_object_name(self) -> str | None:
        return self._held_body_name

    def find_nearest_graspable_body(
        self, x: float, y: float, z: float, *, max_dist_m: float = 0.45
    ) -> str | None:
        """Locate the closest graspable tabletop object body to a 3D observation."""
        graspable = ("red_cup", "blue_bottle", "green_apple", "yellow_box", "red_book")
        best_name: str | None = None
        best_dist = max_dist_m
        for name in graspable:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                continue
            bx, by, bz = self.model.body_pos[bid]
            dist = math.sqrt((bx - x) ** 2 + (by - y) ** 2 + (bz - z) ** 2)
            if dist <= best_dist:
                best_dist = dist
                best_name = name
        return best_name

    def pickup_object(self, body_name: str) -> bool:
        """Attach a graspable tabletop body to the robot's front carry pose."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return False
        self._held_body_id = bid
        self._held_body_name = body_name
        self._sync_held_body_pose()
        mujoco.mj_forward(self.model, self.data)
        return True

    def place_held_object(
        self, x: float, y: float, z: float
    ) -> tuple[str, tuple[float, float, float]] | None:
        """Release the currently held body onto target world coordinates (x, y, z)."""
        if self._held_body_id is None or self._held_body_name is None:
            return None
        name = self._held_body_name
        self.model.body_pos[self._held_body_id] = np.array([x, y, z], dtype=np.float64)
        self._held_body_id = None
        self._held_body_name = None
        mujoco.mj_forward(self.model, self.data)
        return name, (round(x, 3), round(y, 3), round(z, 3))

    def _sync_held_body_pose(self) -> None:
        if self._held_body_id is None:
            return
        rx, ry, ryaw = self.get_robot_pose()
        carry_x = rx + 0.30 * math.cos(ryaw)
        carry_y = ry + 0.30 * math.sin(ryaw)
        self.model.body_pos[self._held_body_id] = np.array([carry_x, carry_y, 0.72], dtype=np.float64)

    def _step_physics(self) -> None:
        mujoco.mj_step(self.model, self.data)
        self._sync_held_body_pose()
        self._step_counter += 1
        if self._viewer is not None and self._step_counter % 4 == 0:
            self._viewer.sync()
        if self._record_frames and self._step_counter % 5 == 0:
            self._recorded_frames.append(self.render_side_by_side())

    @staticmethod
    def _plan_corridor_path(
        cur_x: float, cur_y: float, target_x: float, target_y: float, target_yaw: float
    ) -> list[tuple[float, float, float]]:
        """Route through the central corridor when crossing between different room quadrants."""
        same_x_half = (cur_x >= 0 and target_x >= 0) or (cur_x <= 0 and target_x <= 0)
        same_y_half = (cur_y >= 0 and target_y >= 0) or (cur_y <= 0 and target_y <= 0)
        if same_x_half and same_y_half:
            return [(target_x, target_y, target_yaw)]

        hub_x = 0.0 if not same_x_half else cur_x * 0.35
        hub_y = 0.0 if not same_y_half else cur_y * 0.35
        waypoints: list[tuple[float, float, float]] = []
        if math.hypot(hub_x - cur_x, hub_y - cur_y) > 0.25:
            waypoints.append((hub_x, hub_y, 0.0))
        waypoints.append((target_x, target_y, target_yaw))
        return waypoints

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    @staticmethod
    def _draw_detections(
        ego_image: npt.NDArray[np.uint8],
        overlays: Sequence[DetectionOverlay],
    ) -> npt.NDArray[np.uint8]:
        if not overlays:
            return ego_image
        try:
            from PIL import Image, ImageDraw

            pil_img = Image.fromarray(ego_image)
            draw = ImageDraw.Draw(pil_img)
            w, h = pil_img.size

            footer = ""
            for item in overlays:
                box = item.bbox
                col = item.color_rgb
                draw.rectangle([(box.x1, box.y1), (box.x2, box.y2)], outline=col, width=2)

                cx, cy = round(box.center[0]), round(box.center[1])
                draw.line([(cx - 6, cy), (cx + 6, cy)], fill=col, width=2)
                draw.line([(cx, cy - 6), (cx, cy + 6)], fill=col, width=2)

                if item.label:
                    text_y = max(24, box.y1 - 15)
                    text_x = max(2, min(w - 150, box.x1))
                    tag_w = min(w - text_x - 2, max(90, len(item.label) * 6 + 8))
                    draw.rectangle(
                        [(text_x, text_y), (text_x + tag_w, text_y + 14)],
                        fill=(18, 22, 28),
                    )
                    draw.text((text_x + 3, text_y + 2), item.label, fill=col)

                if item.footer_text:
                    footer = item.footer_text

            if footer:
                draw.rectangle([(0, h - 18), (w, h)], fill=(18, 22, 28))
                draw.text((6, h - 15), footer, fill=(225, 245, 230))
            return np.asarray(pil_img, dtype=np.uint8)
        except ImportError:
            return ego_image

    @staticmethod
    def _draw_hud(
        image: npt.NDArray[np.uint8], status_text: str
    ) -> npt.NDArray[np.uint8]:
        try:
            from PIL import Image, ImageDraw

            pil_img = Image.fromarray(image)
            draw = ImageDraw.Draw(pil_img)
            w, _ = pil_img.size
            draw.rectangle([(0, 0), (w, 22)], fill=(20, 24, 30))
            draw.text((8, 5), f"Overview | Robot Head Cam   [{status_text}]", fill=(235, 240, 245))
            return np.asarray(pil_img, dtype=np.uint8)
        except ImportError:
            return image
