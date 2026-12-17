from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sim_dir = str(REPO_ROOT / "src" / "pi05_agent_sim")
if sim_dir not in sys.path:
    sys.path.insert(0, sim_dir)

from pi05_agent_sim.urdf_loader import load_urdf_to_mujoco


def main() -> int:
    cli = argparse.ArgumentParser(
        description="Inspect, stability-check, and render any custom robot URDF (e.g. Linker Hand L20)."
    )
    cli.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "linker_hand_l20.yaml",
        help="Path to robot YAML profile.",
    )
    cli.add_argument("--urdf", type=Path, default=None, help="Optional direct URDF path override.")
    cli.add_argument("--steps", type=int, default=200, help="MuJoCo stability rollout steps.")
    cli.add_argument(
        "--render-gif",
        type=Path,
        default=None,
        help="Optional output path to save an open->power_grasp demo GIF.",
    )
    args = cli.parse_args()

    cfg: dict[str, Any] = {}
    if args.config.exists():
        loaded = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cfg = loaded

    robot_cfg = cfg.get("robot", {}) if isinstance(cfg.get("robot"), dict) else {}
    sim_cfg = (
        cfg.get("mujoco_stability", {}) if isinstance(cfg.get("mujoco_stability"), dict) else {}
    )
    urdf_path = args.urdf or (REPO_ROOT / str(robot_cfg.get("urdf_path", "")))
    pkg_raw = robot_cfg.get("package_paths", {})
    pkg_paths = {
        str(k): (REPO_ROOT / str(v)).resolve()
        for k, v in (pkg_raw.items() if isinstance(pkg_raw, dict) else ())
    }
    cam_pos_raw = sim_cfg.get("overview_camera_pos", [0.22, -0.22, 0.16])
    cam_pos = (float(cam_pos_raw[0]), float(cam_pos_raw[1]), float(cam_pos_raw[2]))

    robot = load_urdf_to_mujoco(
        urdf_path,
        package_paths=pkg_paths,
        default_kp=float(sim_cfg.get("default_kp", 2.0)),
        timestep=float(sim_cfg.get("timestep", 0.002)),
        joint_armature=float(sim_cfg.get("joint_armature", 0.005)),
        joint_damping=float(sim_cfg.get("joint_damping", 0.15)),
        disable_self_collision=bool(sim_cfg.get("disable_self_collision", True)),
        prefer_convex_collision=bool(sim_cfg.get("prefer_convex_collision", True)),
        add_floor=bool(sim_cfg.get("add_floor", False)),
        attach_camera_body=None,
        overview_camera_pos=cam_pos,
    )

    print(f"Loaded URDF      : {urdf_path}")
    print(f"Movable Joints   : {len(robot.joint_names)} ({list(robot.joint_names[:6])} ...)")
    print(
        f"Body Mass Range  : {float(robot.model.body_mass[1:].min()):.6f} .. "
        f"{float(robot.model.body_mass[1:].max()):.6f} kg"
    )

    synergies = cfg.get("grasp_synergies", {}) if isinstance(cfg.get("grasp_synergies"), dict) else {}
    power_grasp = synergies.get("power_grasp", {}) if isinstance(synergies.get("power_grasp"), dict) else {}
    open_pose = synergies.get("open", {}) if isinstance(synergies.get("open"), dict) else {}

    frames: list[np.ndarray] = []
    half = max(1, args.steps // 2)
    for step_i in range(args.steps):
        alpha = min(1.0, step_i / float(half)) if step_i < half else max(0.0, 2.0 - step_i / float(half))
        targets = {
            j: (1.0 - alpha) * float(open_pose.get(j, 0.0)) + alpha * float(power_grasp.get(j, 0.5))
            for j in robot.joint_names
            if j in robot.actuator_map
        }
        robot.set_joint_targets(targets)
        robot.step(2)
        if args.render_gif is not None and step_i % 5 == 0:
            frames.append(robot.render_camera(camera_name="urdf_overview_cam", width=320, height=240))

    finite = bool(np.isfinite(robot.data.qpos).all() and np.isfinite(robot.data.qacc).all())
    max_qacc = float(np.max(np.abs(robot.data.qacc))) if robot.data.qacc.size > 0 else 0.0
    print(f"Stability Check  : finite={finite}, ncon={robot.data.ncon}, max|qacc|={max_qacc:.4f}")
    if args.render_gif is not None and frames:
        args.render_gif.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(args.render_gif), frames, duration=80, loop=0)
        print(f"Saved Preview GIF: {args.render_gif.resolve()} ({len(frames)} frames)")
    return 0 if finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
