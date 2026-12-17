from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import numpy.typing as npt


def sample_arm_urdf_path() -> Path:
    """Return path to the bundled standard 3-DoF + gripper URDF arm for testing."""
    return Path(__file__).resolve().parent / "assets" / "sample_arm.urdf"


@dataclass
class LoadedURDFRobot:
    """Compiled MuJoCo model/data loaded from a URDF with name-indexed joint actuators."""

    model: mujoco.MjModel
    data: mujoco.MjData
    joint_names: tuple[str, ...]
    actuator_map: dict[str, int]
    camera_name: str | None = None

    def set_joint_targets(self, targets: Mapping[str, float]) -> None:
        """Command position targets by joint name (no hardcoded qpos/ctrl indices)."""
        for jname, val in targets.items():
            act_id = self.actuator_map.get(jname)
            if act_id is None:
                raise KeyError(f"Unknown actuated joint: {jname}")
            self.data.ctrl[act_id] = float(val)

    def get_joint_positions(self) -> dict[str, float]:
        """Read current joint positions indexed by joint name."""
        result: dict[str, float] = {}
        for jname in self.joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                qpos_adr = int(self.model.jnt_qposadr[jid])
                result[jname] = float(self.data.qpos[qpos_adr])
        return result

    def step(self, n_steps: int = 50) -> None:
        """Advance MuJoCo physics by n_steps."""
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)

    def render_camera(
        self,
        *,
        camera_name: str | None = None,
        width: int = 320,
        height: int = 240,
    ) -> npt.NDArray[np.uint8]:
        """Render an RGB image from the injected camera (or default overview)."""
        cam = camera_name or self.camera_name
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        try:
            mujoco.mj_forward(self.model, self.data)
            if cam:
                renderer.update_scene(self.data, camera=cam)
            else:
                renderer.update_scene(self.data)
            frame: npt.NDArray[np.uint8] = np.asarray(renderer.render().copy(), dtype=np.uint8)
            return frame
        finally:
            renderer.close()


def _is_binary_stl(path: Path) -> bool:
    """Return True if path is a valid binary STL (MuJoCo rejects ASCII STL files)."""
    try:
        size = path.stat().st_size
        if size < 84:
            return False
        with path.open("rb") as fh:
            header = fh.read(84)
        n_tris = int.from_bytes(header[80:84], byteorder="little", signed=False)
        return n_tris > 0 and (84 + 50 * n_tris) == size
    except OSError:
        return False


def preprocess_urdf_xml(
    urdf_text: str,
    *,
    mesh_dir: Path | None = None,
    package_paths: Mapping[str, Path] | None = None,
    prefer_convex_collision: bool = True,
) -> str:
    """Resolve ROS package:// mesh URIs, prefer binary .convex.stl collisions, and inject MuJoCo compiler."""
    processed = urdf_text

    # 1. Resolve package://<pkg_name>/<subpath> into local filesystem paths
    def _replace_pkg_uri(match: re.Match[str]) -> str:
        pkg_name = match.group(1)
        rel_path = match.group(2)
        if package_paths and pkg_name in package_paths:
            return (package_paths[pkg_name] / rel_path).as_posix()
        return rel_path

    processed = re.sub(r"package://([^/\"']+)/([^\"']+)", _replace_pkg_uri, processed)

    # 2. Optionally swap <collision> STL meshes to sibling binary *.convex.stl when valid
    if prefer_convex_collision and mesh_dir is not None:

        def _swap_collision_mesh(block: re.Match[str]) -> str:
            text = block.group(0)

            def _sub_file(m: re.Match[str]) -> str:
                raw_path = m.group(1)
                cand = Path(raw_path)
                resolved = cand if cand.is_absolute() else (mesh_dir / cand)
                convex = Path(f"{resolved}.convex.stl")
                if convex.exists() and _is_binary_stl(convex):
                    return f'filename="{raw_path}.convex.stl"'
                return m.group(0)

            return re.sub(r'filename="([^"]+)"', _sub_file, text)

        processed = re.sub(
            r"<collision\b[^>]*>.*?</collision>",
            _swap_collision_mesh,
            processed,
            flags=re.DOTALL,
        )

    # 3. Inject <mujoco><compiler .../></mujoco> block if not already present
    if "<mujoco>" not in processed and "<robot" in processed:
        mesh_attr = f' meshdir="{mesh_dir.as_posix()}"' if mesh_dir is not None else ""
        mujoco_block = (
            f"\n  <mujoco>\n"
            f'    <compiler{mesh_attr} balanceinertia="true" discardvisual="false"/>\n'
            f"  </mujoco>\n"
        )
        processed = re.sub(r"(<robot\b[^>]*>)", rf"\1{mujoco_block}", processed, count=1)

    return processed


def load_urdf_to_mujoco(
    urdf_path: str | Path,
    *,
    package_paths: Mapping[str, Path] | None = None,
    add_position_actuators: bool = True,
    default_kp: float = 80.0,
    timestep: float = 0.002,
    joint_armature: float = 0.005,
    joint_damping: float = 0.15,
    disable_self_collision: bool = False,
    prefer_convex_collision: bool = True,
    add_floor: bool = True,
    attach_camera_body: str | None = "ee_link",
    camera_name: str = "wrist_cam",
    overview_camera_pos: tuple[float, float, float] = (0.95, -0.95, 0.75),
) -> LoadedURDFRobot:
    """Load a standard ROS URDF into MuJoCo via MjSpec, auto-binding actuators and camera.

    Supports both rigid robot arms and lightweight dexterous hands (e.g. Linker Hand L20) via
    ``mjINT_IMPLICITFAST`` integration, joint armature/damping stabilization, optional
    ``.convex.stl`` collision substitution, and internal self-collision masking.
    """
    path = Path(urdf_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"URDF file not found: {path}")

    raw_xml = path.read_text(encoding="utf-8")
    prepared_xml = preprocess_urdf_xml(
        raw_xml,
        mesh_dir=path.parent,
        package_paths=package_paths,
        prefer_convex_collision=prefer_convex_collision,
    )

    spec = mujoco.MjSpec.from_string(prepared_xml)
    spec.option.timestep = float(timestep)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    if add_floor:
        spec.worldbody.add_light(pos=[0.0, 0.0, 3.0], dir=[0.0, 0.0, -1.0])
        spec.worldbody.add_geom(
            name="urdf_floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[3.0, 3.0, 0.1],
            rgba=[0.75, 0.77, 0.80, 1.0],
        )

    # Collect movable joints and attach position actuators automatically
    joint_names: list[str] = []
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if joint_armature > 0.0:
            joint.armature = float(joint_armature)
        jname = str(joint.name)
        joint_names.append(jname)
        if add_position_actuators:
            act = spec.add_actuator(
                name=f"act_{jname}",
                target=jname,
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
            )
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.gainprm[0] = default_kp
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.biasprm[1] = -default_kp
            act.biasprm[2] = -min(10.0, default_kp * 0.1)

    injected_cam: str | None = None
    if attach_camera_body:
        target_body = spec.body(attach_camera_body)
        if target_body is not None:
            target_body.add_camera(
                name=camera_name,
                pos=[0.06, 0.0, 0.04],
                xyaxes=[0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
                fovy=60.0,
            )
            injected_cam = camera_name

    # Also add a default overview camera for quick rendering
    spec.worldbody.add_camera(
        name="urdf_overview_cam",
        pos=list(overview_camera_pos),
        xyaxes=[0.707, 0.707, 0.0, -0.35, 0.35, 0.866],
        fovy=52.0,
    )

    model = spec.compile()
    if joint_damping > 0.0 and model.dof_damping.size > 0:
        model.dof_damping[:] = np.maximum(model.dof_damping, float(joint_damping))
    if disable_self_collision and model.ngeom > 0:
        # Robot geoms collide with world/objects (bit 2) but never self-collide (bit 1)
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "urdf_floor")
        model.geom_contype[:] = 1
        model.geom_conaffinity[:] = 2
        if floor_id >= 0:
            model.geom_contype[floor_id] = 2
            model.geom_conaffinity[floor_id] = 1

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    actuator_map: dict[str, int] = {}
    for jname in joint_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        if aid >= 0:
            actuator_map[jname] = aid

    return LoadedURDFRobot(
        model=model,
        data=data,
        joint_names=tuple(joint_names),
        actuator_map=actuator_map,
        camera_name=injected_cam or "urdf_overview_cam",
    )
