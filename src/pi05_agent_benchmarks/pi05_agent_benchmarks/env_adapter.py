from __future__ import annotations

import math
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt


def _quat_to_axis_angle(quat: Sequence[float]) -> tuple[float, float, float]:
    """Convert xyzw quaternion to 3D axis-angle vector matching robosuite/LIBERO convention."""
    if len(quat) != 4:
        return (0.0, 0.0, 0.0)
    qx, qy, qz, qw = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    qw = max(-1.0, min(1.0, qw))
    den = math.sqrt(max(0.0, 1.0 - qw * qw))
    if den < 1e-6:
        return (0.0, 0.0, 0.0)
    angle = 2.0 * math.acos(qw)
    return (qx * angle / den, qy * angle / den, qz * angle / den)


@dataclass(frozen=True)
class EnvObservation:
    """Unified visual + proprioceptive observation across LIBERO, RoboCasa, and custom MuJoCo."""

    rgb: npt.NDArray[np.uint8]
    depth: npt.NDArray[np.float32] | None
    proprioception: tuple[float, ...]
    task_instruction: str
    step_index: int = 0
    wrist_rgb: npt.NDArray[np.uint8] | None = None
    info: Mapping[str, Any] = field(default_factory=dict)


class EmbodiedEnvAdapter(Protocol):
    """Unified simulator contract decoupling RUA+VLA experiments from benchmark-specific APIs."""

    @property
    def benchmark_name(self) -> str: ...

    @property
    def suite_name(self) -> str: ...

    def reset(self, task_id: int = 0, *, init_state_idx: int = 0) -> EnvObservation: ...

    def step(
        self, action_chunk: Sequence[Sequence[float]]
    ) -> tuple[EnvObservation, bool, bool]: ...

    def is_success(self) -> bool: ...

    def close(self) -> None: ...


class LiberoEnvAdapter:
    """Adapter for LIBERO & LIBERO-Pro 2.0 (MuJoCo/robosuite); imports lazily on GPU/Linux hosts."""

    def __init__(
        self,
        *,
        suite_name: str = "libero_10",
        image_height: int = 256,
        image_width: int = 256,
        camera_name: str = "agentview",
    ) -> None:
        self._suite_name = suite_name
        self._image_height = image_height
        self._image_width = image_width
        self._camera_name = camera_name
        self._env: Any = None
        self._instruction: str = ""
        self._step_index = 0
        self._last_done = False

    @property
    def benchmark_name(self) -> str:
        return "libero"

    @property
    def suite_name(self) -> str:
        return self._suite_name

    def reset(self, task_id: int = 0, *, init_state_idx: int = 0) -> EnvObservation:
        try:
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv
        except ImportError as exc:
            raise RuntimeError(
                "LIBERO is not installed in this environment. "
                "Install from https://github.com/Lifelong-Robot-Learning/LIBERO "
                "(or Zxy-MLlab/LIBERO-PRO for perturbation suites)."
            ) from exc

        if self._env is not None:
            self._env.close()

        bench_dict = benchmark.get_benchmark_dict()
        task_suite = bench_dict[self._suite_name]()
        task = task_suite.get_task(task_id)
        bddl_file = f"{get_libero_path('bddl_files')}/{task.problem_folder}/{task.bddl_file}"

        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=self._image_height,
            camera_widths=self._image_width,
            camera_depths=True,
        )
        self._env.seed(init_state_idx)
        raw_obs = self._env.reset()
        try:
            init_states = task_suite.get_task_init_states(task_id)
            if len(init_states) > 0:
                chosen = init_states[init_state_idx % len(init_states)]
                raw_obs = self._env.set_init_state(chosen)
                # Standard LIBERO 10-step object-settling warmup (no-op open gripper)
                for _ in range(10):
                    raw_obs, _, _, _ = self._env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        except (AttributeError, IndexError, ValueError, OSError):
            pass
        self._instruction = str(task.language)
        self._step_index = 0
        self._last_done = False
        return self._convert_obs(raw_obs)

    def apply_physics_shift(
        self,
        *,
        damping_scale: float = 1.0,
        mass_scale: float = 1.0,
        friction_scale: float = 1.0,
        torque_scale: float = 1.0,
    ) -> dict[str, float]:
        """Apply genuine persistent MuJoCo rigid-body/actuator physics shifts.

        Unlike action-level hacks, this mutates live MuJoCo ``sim.model`` parameters directly
        (never turned off mid-episode) to test real physical embodiment/payload/brownout drift:
        - ``damping_scale``: scales Panda arm joint ``dof_damping[:7]``
        - ``mass_scale``: scales movable rigid-body masses ``body_mass[1:]``
        - ``friction_scale``: scales contact sliding friction ``geom_friction[:, 0]``
        - ``torque_scale``: scales Panda arm ``actuator_forcerange[:7]`` (genuine motor torque cap
          that robosuite's OSC PD controller cannot simply overpower)
        """
        if self._env is None:
            raise RuntimeError("Call reset() before apply_physics_shift()")
        inner = getattr(self._env, "env", self._env)
        sim = getattr(inner, "sim", None)
        if sim is None or not hasattr(sim, "model"):
            return {
                "damping_scale": 1.0,
                "mass_scale": 1.0,
                "friction_scale": 1.0,
                "torque_scale": 1.0,
            }

        model = sim.model
        if abs(damping_scale - 1.0) > 1e-6 and hasattr(model, "dof_damping"):
            # Scale Panda arm joint DOFs (first 7 DOFs) to simulate heavy joint friction/wear
            n_arm = min(7, int(model.dof_damping.shape[0]))
            base = np.maximum(np.asarray(model.dof_damping[:n_arm], dtype=np.float64), 0.5)
            model.dof_damping[:n_arm] = base * float(damping_scale)
        if (
            abs(mass_scale - 1.0) > 1e-6
            and hasattr(model, "body_mass")
            and int(model.body_mass.shape[0]) > 1
        ):
            # Scale non-world movable bodies (index >= 1) to simulate heavier arm/payload
            model.body_mass[1:] = model.body_mass[1:] * float(mass_scale)
        if abs(friction_scale - 1.0) > 1e-6 and hasattr(model, "geom_friction"):
            model.geom_friction[:, 0] = model.geom_friction[:, 0] * float(friction_scale)
        if abs(torque_scale - 1.0) > 1e-6 and hasattr(model, "actuator_forcerange"):
            # Scale Panda joint torque limits (first 7 actuators) to simulate motor brownout
            n_act = min(7, int(model.actuator_forcerange.shape[0]))
            model.actuator_forcerange[:n_act] = model.actuator_forcerange[:n_act] * float(
                torque_scale
            )
            if hasattr(model, "actuator_forcelimited"):
                model.actuator_forcelimited[:n_act] = 1
        if hasattr(sim, "forward"):
            sim.forward()
        return {
            "damping_scale": float(damping_scale),
            "mass_scale": float(mass_scale),
            "friction_scale": float(friction_scale),
            "torque_scale": float(torque_scale),
        }

    def step(
        self, action_chunk: Sequence[Sequence[float]]
    ) -> tuple[EnvObservation, bool, bool]:
        if self._env is None:
            raise RuntimeError("Call reset() before step()")
        raw_obs: dict[str, Any] = {}
        done = False
        for action in action_chunk:
            raw_obs, _, done, _ = self._env.step(list(action))
            self._step_index += 1
            if done:
                break
        self._last_done = bool(done)
        return self._convert_obs(raw_obs), self._last_done, self.is_success()

    def is_success(self) -> bool:
        if self._env is None:
            return False
        return bool(self._env.check_success())

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def _convert_obs(self, raw_obs: Mapping[str, Any]) -> EnvObservation:
        rgb_key = f"{self._camera_name}_image"
        depth_key = f"{self._camera_name}_depth"
        raw_rgb = raw_obs.get(rgb_key)
        if raw_rgb is None:
            rgb = np.zeros((self._image_height, self._image_width, 3), dtype=np.uint8)
        else:
            # Flip 180 deg to match official LIBERO / LeRobot / OpenVLA image orientation
            rgb = np.ascontiguousarray(np.asarray(raw_rgb, dtype=np.uint8)[::-1, ::-1])

        raw_wrist = raw_obs.get("robot0_eye_in_hand_image")
        wrist_rgb = (
            np.ascontiguousarray(np.asarray(raw_wrist, dtype=np.uint8)[::-1, ::-1])
            if raw_wrist is not None
            else None
        )

        depth_raw = raw_obs.get(depth_key)
        depth = np.asarray(depth_raw, dtype=np.float32) if depth_raw is not None else None

        # Official 8-DoF LIBERO state: [eef_pos (3), axis_angle (3), gripper_qpos (2)]
        ee_pos = tuple(float(x) for x in raw_obs.get("robot0_eef_pos", (0.0, 0.0, 0.0)))
        ee_axis = _quat_to_axis_angle(raw_obs.get("robot0_eef_quat", (0.0, 0.0, 0.0, 1.0)))
        gripper = tuple(float(x) for x in raw_obs.get("robot0_gripper_qpos", (0.0, 0.0)))
        prop = ee_pos + ee_axis + gripper
        return EnvObservation(
            rgb=rgb,
            depth=depth,
            proprioception=prop,
            task_instruction=self._instruction,
            step_index=self._step_index,
            wrist_rgb=wrist_rgb,
        )


class LiberoProEnvAdapter(LiberoEnvAdapter):
    """Adapter for LIBERO-10 / LIBERO-Object / LIBERO-Goal and official LIBERO-PRO OOD suites.

    Supports both standard LIBERO suites (``libero_10``, ``libero_spatial``, ``libero_object``,
    ``libero_goal``) and ``Zxy-MLlab/LIBERO-PRO`` persistent perturbation suites (``object``,
    ``swap``, ``lan``, ``env``, ``task``) when ``LIBERO_PRO_ROOT`` or ``libero_pro_root`` is
    provided.
    """

    VALID_PRO_PERTURBATIONS: frozenset[str] = frozenset(
        {"none", "object", "swap", "lan", "env", "task"}
    )

    def __init__(
        self,
        *,
        suite_name: str = "libero_10",
        pro_perturbation: str = "none",
        libero_pro_root: str | Path | None = None,
        image_height: int = 256,
        image_width: int = 256,
        camera_name: str = "agentview",
    ) -> None:
        if pro_perturbation not in self.VALID_PRO_PERTURBATIONS:
            raise ValueError(
                f"pro_perturbation must be one of {sorted(self.VALID_PRO_PERTURBATIONS)}"
            )
        super().__init__(
            suite_name=suite_name,
            image_height=image_height,
            image_width=image_width,
            camera_name=camera_name,
        )
        self._pro_perturbation = pro_perturbation
        env_root = os.environ.get("LIBERO_PRO_ROOT", "").strip()
        chosen_root = Path(libero_pro_root) if libero_pro_root is not None else (
            Path(env_root) if env_root else None
        )
        self._pro_root = chosen_root

    @property
    def benchmark_name(self) -> str:
        return (
            f"libero_pro_{self._pro_perturbation}"
            if self._pro_perturbation != "none"
            else "libero"
        )

    @property
    def pro_perturbation(self) -> str:
        return self._pro_perturbation

    def resolve_bddl_root(self) -> Path | None:
        """Locate optional LIBERO-PRO perturbed BDDL root directory if installed."""
        if self._pro_root is None:
            return None
        candidates = (
            self._pro_root / "libero" / "libero" / "bddl_files",
            self._pro_root / "bddl_files",
            self._pro_root,
        )
        for cand in candidates:
            if cand.exists():
                return cand
        return None

    def reset(self, task_id: int = 0, *, init_state_idx: int = 0) -> EnvObservation:
        if self._pro_perturbation == "none":
            return super().reset(task_id=task_id, init_state_idx=init_state_idx)

        if self._pro_root is not None and self._pro_root.exists():
            root_str = str(self._pro_root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)

        bddl_root = self.resolve_bddl_root()
        if bddl_root is None:
            raise RuntimeError(
                f"LIBERO-PRO perturbation '{self._pro_perturbation}' requested, but LIBERO_PRO_ROOT "
                "is not configured or missing. Clone https://github.com/Zxy-MLlab/LIBERO-PRO and "
                "pass --libero-pro-root /path/to/LIBERO-PRO (or set LIBERO_PRO_ROOT)."
            )

        try:
            from libero.libero import benchmark
            from libero.libero.envs import OffScreenRenderEnv
        except ImportError as exc:
            raise RuntimeError(
                "LIBERO-PRO package could not be imported; check LIBERO_PRO_ROOT installation."
            ) from exc

        if self._env is not None:
            self._env.close()

        bench_dict = benchmark.get_benchmark_dict()
        candidate_suite = f"{self._suite_name}_{self._pro_perturbation}"
        resolved_suite = candidate_suite if candidate_suite in bench_dict else self._suite_name
        task_suite = bench_dict[resolved_suite]()
        task = task_suite.get_task(task_id)
        bddl_file = str(bddl_root / task.problem_folder / task.bddl_file)

        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=self._image_height,
            camera_widths=self._image_width,
            camera_depths=True,
        )
        self._env.seed(init_state_idx)
        raw_obs = self._env.reset()
        try:
            init_states = task_suite.get_task_init_states(task_id)
            if len(init_states) > 0:
                chosen = init_states[init_state_idx % len(init_states)]
                raw_obs = self._env.set_init_state(chosen)
                for _ in range(10):
                    raw_obs, _, _, _ = self._env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        except (AttributeError, IndexError, ValueError, OSError):
            pass
        self._instruction = str(task.language)
        self._step_index = 0
        self._last_done = False
        return self._convert_obs(raw_obs)


class RoboCasaEnvAdapter:
    """Adapter for RoboCasa mobile-manipulation kitchen suites (MuJoCo/robosuite)."""

    def __init__(
        self,
        *,
        env_name: str = "PnPCounterToCab",
        robots: str = "PandaOmron",
        image_height: int = 256,
        image_width: int = 256,
    ) -> None:
        self._env_name = env_name
        self._robots = robots
        self._image_height = image_height
        self._image_width = image_width
        self._env: Any = None
        self._instruction: str = ""
        self._step_index = 0

    @property
    def benchmark_name(self) -> str:
        return "robocasa"

    @property
    def suite_name(self) -> str:
        return self._env_name

    def reset(self, task_id: int = 0, *, init_state_idx: int = 0) -> EnvObservation:
        del init_state_idx
        try:
            import robocasa  # noqa: F401
            import robosuite
        except ImportError as exc:
            raise RuntimeError(
                "RoboCasa is not installed in this environment. "
                "Install from https://github.com/robocasa/robocasa."
            ) from exc

        if self._env is None:
            self._env = robosuite.make(
                env_name=self._env_name,
                robots=self._robots,
                has_renderer=False,
                has_offscreen_renderer=True,
                use_camera_obs=True,
                camera_depths=True,
                camera_heights=self._image_height,
                camera_widths=self._image_width,
            )
        raw_obs = self._env.reset()
        meta = self._env.get_ep_meta() if hasattr(self._env, "get_ep_meta") else {}
        self._instruction = str(meta.get("lang", f"{self._env_name} #{task_id}"))
        self._step_index = 0
        return self._convert_obs(raw_obs)

    def step(
        self, action_chunk: Sequence[Sequence[float]]
    ) -> tuple[EnvObservation, bool, bool]:
        if self._env is None:
            raise RuntimeError("Call reset() before step()")
        raw_obs: dict[str, Any] = {}
        done = False
        for action in action_chunk:
            raw_obs, _, done, _ = self._env.step(np.asarray(action, dtype=np.float64))
            self._step_index += 1
            if done:
                break
        return self._convert_obs(raw_obs), bool(done), self.is_success()

    def is_success(self) -> bool:
        if self._env is None or not hasattr(self._env, "_check_success"):
            return False
        return bool(self._env._check_success())

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def _convert_obs(self, raw_obs: Mapping[str, Any]) -> EnvObservation:
        rgb_raw = raw_obs.get("robot0_agentview_left_image")
        if rgb_raw is None:
            rgb_raw = np.zeros((self._image_height, self._image_width, 3), dtype=np.uint8)
        depth_raw = raw_obs.get("robot0_agentview_left_depth")
        depth = np.asarray(depth_raw, dtype=np.float32) if depth_raw is not None else None
        ee_pos = raw_obs.get("robot0_eef_pos", ())
        return EnvObservation(
            rgb=np.asarray(rgb_raw, dtype=np.uint8),
            depth=depth,
            proprioception=tuple(float(x) for x in ee_pos),
            task_instruction=self._instruction,
            step_index=self._step_index,
        )
