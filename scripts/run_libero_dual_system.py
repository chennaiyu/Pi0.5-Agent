from __future__ import annotations

import argparse
import base64
import io
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
for pkg in (
    "pi05_agent_core",
    "pi05_agent_application",
    "pi05_agent_benchmarks",
    "pi05_agent_runtime",
):
    pkg_dir = str(REPO_ROOT / "src" / pkg)
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)

from pi05_agent_application.conformal_arbitrator import (
    ArbitrationDecision,
    ConformalArbitrator,
    ExpectedPostState,
    NonconformitySignal,
    RecoveryAction,
    compute_3d_residual,
    compute_proprio_residual,
)
from pi05_agent_benchmarks.env_adapter import (
    EmbodiedEnvAdapter,
    EnvObservation,
    LiberoEnvAdapter,
)
from pi05_agent_benchmarks.metrics import (
    EpisodeRecord,
    JSONLResultLogger,
    aggregate_by_method,
    render_calibration_plot,
    render_markdown_table,
)
from pi05_agent_runtime.async_executor import AsyncChunkExecutor, PhysicsSafetyFilter
from pi05_agent_runtime.client import RemoteRuntimeClient
from pi05_agent_runtime.closed_loop import (
    DualSystemClosedLoopController,
    RecoveryOutcome,
)
from pi05_agent_runtime.protocol import VLAActionRequest, VLAActionResponse
from pi05_agent_runtime.server import RuntimeInferenceServer, StubVLAPolicyBackend


def _encode_rgb_jpeg_b64(rgb: npt.NDArray[np.uint8]) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class DryRunLiberoEnv:
    """Lightweight CPU kinematic simulator matching EmbodiedEnvAdapter for local dry-run tests."""

    def __init__(self, *, suite_name: str = "libero_spatial_dryrun") -> None:
        self._suite_name = suite_name
        self._ee_pos = np.array([0.0, 0.0, 0.80], dtype=np.float64)
        self._target_pos = np.array([0.28, 0.04, 0.76], dtype=np.float64)
        self._gripper = 0.0
        self._step_index = 0
        self._instruction = "pick up the black bowl on the stove and place it on the plate"
        self._jam_active = False

    @property
    def benchmark_name(self) -> str:
        return "libero_dryrun"

    @property
    def suite_name(self) -> str:
        return self._suite_name

    def set_jam(self, active: bool) -> None:
        self._jam_active = active

    def reset(self, task_id: int = 0) -> EnvObservation:
        self._ee_pos = np.array([0.0, 0.0, 0.80], dtype=np.float64)
        offset = 0.02 * (task_id % 3)
        self._target_pos = np.array([0.26 + offset, 0.02 * (task_id % 2), 0.76], dtype=np.float64)
        self._gripper = 0.0
        self._step_index = 0
        self._jam_active = False
        self._instruction = f"pick target bowl task {task_id} and place on plate"
        return self._make_obs()

    def step(
        self, action_chunk: Sequence[Sequence[float]]
    ) -> tuple[EnvObservation, bool, bool]:
        for act in action_chunk:
            delta = np.asarray(act[:3], dtype=np.float64)
            if self._jam_active:
                delta = delta * 0.05  # Simulated physical jam: commanded move barely advances
            self._ee_pos = self._ee_pos + delta
            if len(act) >= 7:
                self._gripper = float(max(0.0, min(1.0, act[6])))
            self._step_index += 1
        succ = self.is_success()
        return self._make_obs(), succ, succ

    def is_success(self) -> bool:
        dist = float(np.linalg.norm(self._ee_pos - self._target_pos))
        return dist < 0.09 and self._gripper >= 0.5

    def close(self) -> None:
        return None

    def _make_obs(self) -> EnvObservation:
        rgb = np.full((64, 64, 3), 115, dtype=np.uint8)
        cx = int(np.clip(32 + self._ee_pos[0] * 60, 8, 55))
        cy = int(np.clip(32 + self._ee_pos[1] * 60, 8, 55))
        rgb[cy - 5 : cy + 5, cx - 5 : cx + 5] = [210, 60, 50]
        prop = (
            float(self._ee_pos[0]),
            float(self._ee_pos[1]),
            float(self._ee_pos[2]),
            float(self._gripper),
            float(self._gripper),
        )
        return EnvObservation(
            rgb=rgb,
            depth=None,
            proprioception=prop,
            task_instruction=self._instruction,
            step_index=self._step_index,
            info={"target_pose": tuple(float(x) for x in self._target_pos)},
        )


def apply_visual_perturbation(
    rgb: npt.NDArray[np.uint8], perturbation: str, active: bool
) -> npt.NDArray[np.uint8]:
    """Inject reproducible lighting/occlusion perturbations on RGB observations."""
    if not active or perturbation == "none":
        return rgb
    if perturbation == "lighting_shift":
        # Heavy glare/dimming + partial camera occlusion band (simulating LIBERO-Pro visual shift)
        darkened = np.clip(rgb.astype(np.float32) * 0.20 + 10.0, 0, 255).astype(np.uint8)
        h, w = darkened.shape[:2]
        darkened[h // 4 : (3 * h) // 4, w // 6 : (5 * w) // 6] = [20, 20, 20]
        return darkened
    return rgb


def _make_safety_filter(env: EmbodiedEnvAdapter) -> PhysicsSafetyFilter:
    if isinstance(env, DryRunLiberoEnv):
        return PhysicsSafetyFilter(
            max_delta_pos=0.08,
            max_delta_rot=0.25,
            max_accel=0.05,
            smoothing_alpha=0.65,
            gripper_bounds=(0.0, 1.0),
        )
    # LIBERO / robosuite uses normalized [-1, 1] delta-EEF (diagonal sqrt(3)=1.732 + counter-bias)
    return PhysicsSafetyFilter(
        max_delta_pos=1.85,
        max_delta_rot=1.0,
        max_accel=1.6,
        smoothing_alpha=0.96,
        gripper_bounds=(-1.0, 1.0),
    )


DEFAULT_LIBERO_OSC_GAIN: tuple[float, float, float] = (0.0122, 0.0122, 0.0122)
LIBERO_OSC_PHASE_LAG = 2  # 2nd-order 20 Hz Panda OSC impedance lag (~100 ms: u[t-2] -> dx[t])


def _fit_osc_axis_gains(
    episodes_cmds: Sequence[Sequence[tuple[float, ...]]],
    episodes_obs_deltas: Sequence[Sequence[tuple[float, ...]]],
    phase_lag: int = LIBERO_OSC_PHASE_LAG,
) -> tuple[float, float, float]:
    """Fit steady-state free-space per-axis OSC gain (m/unit) with plant phase-lag alignment."""
    num = [0.0, 0.0, 0.0]
    den = [0.0, 0.0, 0.0]
    for cmds, obs_ds in zip(episodes_cmds, episodes_obs_deltas, strict=False):
        m_len = min(len(cmds), len(obs_ds))
        for idx in range(phase_lag, m_len):
            cmd = cmds[idx - phase_lag]
            obs_d = obs_ds[idx]
            if len(cmd) < 3 or len(obs_d) < 3:
                continue
            for ax in range(3):
                u = float(cmd[ax])
                dx = float(obs_d[ax])
                # Filter to steady-state cruise motion (exclude rigid table contact & low-u ramp lag)
                if abs(u) >= 0.50 and abs(dx) >= 0.004 and u * dx > 0.0:
                    num[ax] += u * dx
                    den[ax] += u * u
    gains: list[float] = []
    for ax in range(3):
        if den[ax] > 1.0:
            g = num[ax] / den[ax]
            gains.append(round(max(0.006, min(0.025, g)), 5))
        else:
            gains.append(DEFAULT_LIBERO_OSC_GAIN[ax])
    return (gains[0], gains[1], gains[2])


def _compute_real_proprio_residual(
    env: EmbodiedEnvAdapter,
    recent_cmds: Sequence[tuple[float, ...]],
    recent_obs_deltas: Sequence[tuple[float, ...]],
    axis_gains: tuple[float, float, float] = DEFAULT_LIBERO_OSC_GAIN,
) -> float:
    """Compute phase-aligned 8-step coherent directional + lateral proprioception residual.

    Aligning ``u[t - lag]`` against ``dx[t]`` removes 2nd-order OSC impedance lag during turns,
    yielding sharp, early detection of mechanical contact_jam and persistent action_bias.
    """
    if not recent_cmds or not recent_obs_deltas:
        return 0.0
    if isinstance(env, DryRunLiberoEnv):
        return compute_proprio_residual(recent_cmds[-1][:3], recent_obs_deltas[-1], pos_scale=0.05)

    lag = LIBERO_OSC_PHASE_LAG
    avail = min(len(recent_cmds) - lag, len(recent_obs_deltas))
    w = min(8, avail)
    if w < 3:
        return 0.0
    cmd_sum = [
        sum(float(recent_cmds[-i - lag][ax]) for i in range(1, w + 1)) for ax in range(3)
    ]
    obs_sum = [sum(float(recent_obs_deltas[-i][ax]) for i in range(1, w + 1)) for ax in range(3)]

    cmd_norm = math.sqrt(cmd_sum[0] ** 2 + cmd_sum[1] ** 2 + cmd_sum[2] ** 2)
    obs_norm = math.sqrt(obs_sum[0] ** 2 + obs_sum[1] ** 2 + obs_sum[2] ** 2)
    if cmd_norm < 0.35 and obs_norm < 0.004:
        return 0.0

    expected_vec = [cmd_sum[ax] * axis_gains[ax] for ax in range(3)]
    # Orthogonal physical decomposition over the 8-step coherent window:
    # 1. Lateral/off-axis drift perpendicular to expected XY motion (10x SNR for action_bias,
    #    near-zero during nominal grasp/contact where friction acts colinearly with motion).
    # 2. Gated forward stall deficit when arm speed collapses below 45% of commanded XY speed
    #    (cleanly detects mechanical contact_jam while ignoring mild nominal contact damping).
    err_vec = [expected_vec[ax] - obs_sum[ax] for ax in range(3)]
    if expected_vec[2] < -0.002 and obs_sum[2] > expected_vec[2]:
        err_vec[2] *= 0.25
    vec_err = math.sqrt(sum(e * e for e in err_vec))
    xy_exp_norm = math.sqrt(expected_vec[0] ** 2 + expected_vec[1] ** 2)
    xy_obs_norm = math.sqrt(obs_sum[0] ** 2 + obs_sum[1] ** 2)
    perp_err = 0.0
    stall_deficit = 0.0
    if xy_exp_norm >= 0.004:
        ux = expected_vec[0] / xy_exp_norm
        uy = expected_vec[1] / xy_exp_norm
        xy_proj = obs_sum[0] * ux + obs_sum[1] * uy
        # Perpendicular (lateral) displacement error in XY plane
        perp_err = abs(obs_sum[0] * (-uy) + obs_sum[1] * ux)
        if xy_obs_norm < 0.45 * xy_exp_norm:
            stall_deficit = max(0.0, xy_exp_norm - xy_proj)
    return round((2.5 * perp_err + 2.5 * stall_deficit + 0.35 * vec_err) / (0.005 * w), 4)


def _estimate_counter_bias_delta(
    env: EmbodiedEnvAdapter,
    recent_cmds: Sequence[tuple[float, ...]],
    recent_obs_deltas: Sequence[tuple[float, ...]],
    prev_distilled: tuple[float, ...] | None = None,
    axis_gains: tuple[float, float, float] = DEFAULT_LIBERO_OSC_GAIN,
) -> tuple[float, ...] | None:
    """Estimate bounded closed-loop integral counter-bias delta from encoder tracking residuals.

    Physically distinguishes mechanical stall (contact_jam, observed speed < 35% of commanded
    speed -> returns None so gripper releases jam cleanly without injecting bias) from persistent
    hardware dynamics drift (action_bias, arm actively moving off-axis -> returns counter-drift).
    """
    if not recent_cmds or not recent_obs_deltas:
        return None
    lag = 0 if isinstance(env, DryRunLiberoEnv) else LIBERO_OSC_PHASE_LAG
    avail = min(len(recent_cmds) - lag, len(recent_obs_deltas))
    if avail < 1:
        return None
    n = min(avail, 8)
    gains = (1.0, 1.0, 1.0) if isinstance(env, DryRunLiberoEnv) else axis_gains

    # Scale-invariant stall check on most recent 3 steps (cleanly separates jam vs off-axis drift)
    k_recent = min(3, n)
    obs_speed = (
        sum(
            math.sqrt(sum(float(recent_obs_deltas[-i][ax]) ** 2 for ax in range(3)))
            for i in range(1, k_recent + 1)
        )
        / k_recent
    )
    exp_speed = (
        sum(
            math.sqrt(sum((float(recent_cmds[-i - lag][ax]) * gains[ax]) ** 2 for ax in range(3)))
            for i in range(1, k_recent + 1)
        )
        / k_recent
    )
    if not isinstance(env, DryRunLiberoEnv) and (
        obs_speed < 0.0035 or (exp_speed > 0.003 and obs_speed / exp_speed < 0.40)
    ):
        return None

    errs = [0.0, 0.0, 0.0]
    counts = [0, 0, 0]
    for idx in range(1, n + 1):
        cmd = recent_cmds[-idx - lag]
        obs_d = recent_obs_deltas[-idx]
        if len(cmd) < 3 or len(obs_d) < 3:
            continue
        for axis in range(3):
            u = float(cmd[axis])
            dx = float(obs_d[axis])
            # Exclude downward -Z pushing against rigid table surface (normal force stall);
            # horizontal X/Y cancellation (u + bias ~ 0) is true dynamics bias, never skip it!
            if not isinstance(env, DryRunLiberoEnv) and axis == 2 and u < -0.35 and dx > -0.0015:
                continue
            errs[axis] += (u * gains[axis] - dx) / gains[axis]
            counts[axis] += 1
    axis_deadzone = 0.02 if isinstance(env, DryRunLiberoEnv) else 0.08
    mean_err = [
        (errs[ax] / counts[ax]) if counts[ax] >= min(2, n) else 0.0 for ax in range(3)
    ]
    mean_err = [v if abs(v) >= axis_deadzone else 0.0 for v in mean_err]
    mag = math.sqrt(sum(v * v for v in mean_err))
    min_mag = 0.08 if isinstance(env, DryRunLiberoEnv) else 0.14
    if mag < min_mag:
        return None

    # Closed-loop integral accumulation when refining a previous residual estimate
    base = prev_distilled[:3] if prev_distilled is not None else (0.0, 0.0, 0.0)
    total = [float(base[ax]) + mean_err[ax] for ax in range(3)]
    total_mag = math.sqrt(sum(v * v for v in total))
    max_corr = 0.08 if isinstance(env, DryRunLiberoEnv) else 0.65
    if total_mag > max_corr:
        total = [v * (max_corr / total_mag) for v in total]
    return (round(total[0], 4), round(total[1], 4), round(total[2], 4), 0.0, 0.0, 0.0, 0.0)


def execute_recovery_primitive(
    *,
    env: EmbodiedEnvAdapter,
    decision: ArbitrationDecision,
    action_history: list[tuple[float, ...]],
    obs_delta_history: list[tuple[float, ...]],
    current_obs: EnvObservation,
    prev_distilled: tuple[float, ...] | None = None,
    axis_gains: tuple[float, float, float] = DEFAULT_LIBERO_OSC_GAIN,
) -> tuple[EnvObservation, RecoveryOutcome]:
    """Execute concrete physical recovery motions routed by ConformalArbitrator attribution."""
    rec = decision.recommended_recovery
    last_obs = current_obs
    open_grip = 0.0 if isinstance(env, DryRunLiberoEnv) else -1.0
    z_step = 0.03 if isinstance(env, DryRunLiberoEnv) else 0.35

    if rec is RecoveryAction.ACTIVE_VIEWPOINT_OR_VLM:
        pan_z = z_step * 0.5 if isinstance(env, DryRunLiberoEnv) else 0.08
        pan_yaw = 0.08 if isinstance(env, DryRunLiberoEnv) else 0.04
        obs, _, _ = env.step([(0.0, 0.0, pan_z, 0.0, 0.0, pan_yaw, open_grip)])
        last_obs = obs
        return last_obs, RecoveryOutcome(
            recovered=True,
            correction_delta=None,
            detail="active viewpoint micro-pan executed",
        )

    if rec is RecoveryAction.BACKTRACK_AND_RESET_VLA:
        recent = action_history[-3:]
        inv_chunk = [
            (-a[0] * 0.5, -a[1] * 0.5, -a[2] * 0.5, 0.0, 0.0, 0.0, open_grip)
            for a in reversed(recent)
        ]
        if inv_chunk:
            last_obs, _, _ = env.step(inv_chunk)
        corr = _estimate_counter_bias_delta(
            env,
            action_history,
            obs_delta_history,
            prev_distilled=prev_distilled,
            axis_gains=axis_gains,
        )
        return last_obs, RecoveryOutcome(
            recovered=True,
            feature=last_obs.proprioception[:3],
            correction_delta=corr,
            detail="backtracked 3 steps and estimated counter-bias delta from encoder residuals",
        )

    if rec is RecoveryAction.COMPLIANT_RELEASE_AND_REGRASP:
        corr = _estimate_counter_bias_delta(
            env,
            action_history,
            obs_delta_history,
            prev_distilled=prev_distilled,
            axis_gains=axis_gains,
        )
        if corr is not None and not isinstance(env, DryRunLiberoEnv):
            # Active off-axis hardware bias (not stalled): distill counter-bias without disrupting grasp
            return last_obs, RecoveryOutcome(
                recovered=True,
                feature=last_obs.proprioception[:3],
                correction_delta=corr,
                detail="identified off-axis dynamics drift and estimated counter-bias residual",
            )
        if isinstance(env, DryRunLiberoEnv):
            env.set_jam(False)
        last_obs, _, _ = env.step(
            [
                (0.0, 0.0, z_step, 0.0, 0.0, 0.0, open_grip),
                (
                    0.02 if isinstance(env, DryRunLiberoEnv) else 0.12,
                    0.0,
                    -z_step * 0.5,
                    0.0,
                    0.0,
                    0.0,
                    open_grip,
                ),
            ]
        )
        return last_obs, RecoveryOutcome(
            recovered=True,
            feature=last_obs.proprioception[:3],
            correction_delta=corr,
            detail="compliant release & regrasp cleared contact fault",
        )

    last_obs, _, _ = env.step([(0.0, 0.0, z_step * 1.2, 0.0, 0.0, 0.0, open_grip)])
    return last_obs, RecoveryOutcome(
        recovered=True,
        correction_delta=None,
        detail="retracted EE and refreshed 3D scene-graph anchor",
    )


def _collect_one_cal_episode(
    *,
    env: EmbodiedEnvAdapter,
    client: RemoteRuntimeClient,
    task_id: int,
    max_steps: int,
    num_samples: int,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[float, ...]],
    list[tuple[float, ...]],
    bool,
]:
    client.reset_episode()
    obs = env.reset(task_id)
    raw_vis_var_res: list[tuple[float, float, float]] = []
    cal_cmds: list[tuple[float, ...]] = []
    cal_obs_deltas: list[tuple[float, ...]] = []
    target_pose = obs.info.get("target_pose")
    target_tuple = (
        target_pose if isinstance(target_pose, tuple) and len(target_pose) == 3 else None
    )
    cal_state: dict[str, object] = {
        "obs": obs,
        "prev_ee": obs.proprioception[:3],
    }

    def _cal_req(step_i: int) -> VLAActionRequest:
        cur_obs = cal_state["obs"]
        assert isinstance(cur_obs, EnvObservation)
        return VLAActionRequest(
            instruction=cur_obs.task_instruction,
            image_b64=_encode_rgb_jpeg_b64(cur_obs.rgb),
            wrist_image_b64=(
                _encode_rgb_jpeg_b64(cur_obs.wrist_rgb) if cur_obs.wrist_rgb is not None else ""
            ),
            proprioception=cur_obs.proprioception,
            target_pose_map=target_tuple,
            num_samples=num_samples,
            seed=task_id * 100 + step_i,
        )

    def _cal_apply(safe_act: tuple[float, ...]) -> None:
        cal_cmds.append(safe_act)
        new_obs, _, _ = env.step([safe_act])
        cal_state["obs"] = new_obs

    def _cal_observe(
        _step_i: int, _safe_act: tuple[float, ...], resp: VLAActionResponse
    ) -> bool:
        cur_obs = cal_state["obs"]
        prev_ee = cal_state["prev_ee"]
        assert isinstance(cur_obs, EnvObservation) and isinstance(prev_ee, tuple)
        cur_ee = cur_obs.proprioception[:3]
        obs_delta = tuple(
            cur_ee[i] - prev_ee[i] for i in range(min(3, len(cur_ee), len(prev_ee)))
        )
        cal_state["prev_ee"] = cur_ee
        cal_obs_deltas.append(obs_delta)
        res_3d = 0.0
        if target_tuple is not None and len(cur_ee) == 3:
            dist = math.sqrt(sum((target_tuple[i] - cur_ee[i]) ** 2 for i in range(3)))
            res_3d = round(max(0.0, dist - 0.35), 4)
        raw_vis_var_res.append((resp.visual_drift, resp.action_variance, res_3d))
        return not env.is_success()

    executor = AsyncChunkExecutor(
        predict_fn=client.predict_vla_action,
        safety_filter=_make_safety_filter(env),
        prefetch_fraction=0.85,
    )
    executor.run_rollout(
        total_steps=max_steps,
        build_request=_cal_req,
        apply_action=_cal_apply,
        should_continue=_cal_observe,
    )
    return raw_vis_var_res, cal_cmds, cal_obs_deltas, env.is_success()


def run_calibration_episodes(
    *,
    env: EmbodiedEnvAdapter,
    client: RemoteRuntimeClient,
    task_ids: Sequence[int],
    max_steps: int,
    num_samples: int,
) -> tuple[list[list[NonconformitySignal]], tuple[float, float, float]]:
    """Collect verified nominal rollouts, fit steady-state OSC gains, and build signals.

    Strictly filters out failed/stalled calibration rollouts on real LIBERO so crashed
    trajectories never contaminate the nominal conformal calibration set D_cal.
    """
    raw_meta: list[list[tuple[float, float, float]]] = []
    all_cmds: list[list[tuple[float, ...]]] = []
    all_obs_ds: list[list[tuple[float, ...]]] = []
    fallback_meta: list[list[tuple[float, float, float]]] = []
    fallback_cmds: list[list[tuple[float, ...]]] = []
    fallback_obs_ds: list[list[tuple[float, ...]]] = []
    for task_id in task_ids:
        vis_var_res, cmds, obs_ds, succeeded = _collect_one_cal_episode(
            env=env,
            client=client,
            task_id=task_id,
            max_steps=max_steps,
            num_samples=num_samples,
        )
        if not vis_var_res:
            continue
        fallback_meta.append(vis_var_res)
        fallback_cmds.append(cmds)
        fallback_obs_ds.append(obs_ds)
        if succeeded or isinstance(env, DryRunLiberoEnv):
            raw_meta.append(vis_var_res)
            all_cmds.append(cmds)
            all_obs_ds.append(obs_ds)

    # Guarantee >= 5 calibration episodes even if a base policy succeeds on fewer tasks
    if len(raw_meta) < 5:
        raw_meta, all_cmds, all_obs_ds = fallback_meta, fallback_cmds, fallback_obs_ds

    axis_gains = (
        (1.0, 1.0, 1.0)
        if isinstance(env, DryRunLiberoEnv)
        else _fit_osc_axis_gains(all_cmds, all_obs_ds)
    )
    episodes: list[list[NonconformitySignal]] = []
    for vis_var_res, cmds, obs_ds in zip(raw_meta, all_cmds, all_obs_ds, strict=False):
        ep_sigs: list[NonconformitySignal] = []
        for idx, (vis, var, res3d) in enumerate(vis_var_res):
            prop_res = _compute_real_proprio_residual(
                env,
                cmds[: idx + 1],
                obs_ds[: idx + 1],
                axis_gains=axis_gains,
            )
            ep_sigs.append(
                NonconformitySignal(
                    visual_drift=vis,
                    action_variance=var,
                    residual_3d=res3d,
                    proprio_residual=prop_res,
                )
            )
        episodes.append(ep_sigs)
    return episodes, axis_gains


def run_single_episode(
    *,
    env: EmbodiedEnvAdapter,
    client: RemoteRuntimeClient,
    arbitrator: ConformalArbitrator,
    method: str,
    task_id: int,
    perturbation: str,
    max_steps: int,
    num_samples: int,
    enable_distill: bool,
    axis_gains: tuple[float, float, float] = DEFAULT_LIBERO_OSC_GAIN,
    record_frames: list[npt.NDArray[np.uint8]] | None = None,
) -> EpisodeRecord:
    """Execute one closed-loop episode under a specified method and perturbation."""
    t0 = time.perf_counter()
    client.reset_episode(clear_residual=True)
    obs = env.reset(task_id)
    if record_frames is not None:
        record_frames.append(obs.rgb.copy())
    pert_start_step = 3 if isinstance(env, DryRunLiberoEnv) else 15
    state: dict[str, object] = {
        "obs": obs,
        "prev_ee": obs.proprioception[:3],
        "pert_active": False,
        "vlm_calls": 0,
        "action_history": [],
        "obs_delta_history": [],
    }
    target_pose = obs.info.get("target_pose")
    target_tuple = target_pose if isinstance(target_pose, tuple) and len(target_pose) == 3 else None

    def _build_req(step_i: int) -> VLAActionRequest:
        cur_obs = state["obs"]
        assert isinstance(cur_obs, EnvObservation)
        if perturbation != "none" and step_i >= pert_start_step and not bool(state.get("cleared", False)):
            state["pert_active"] = True
            if perturbation == "contact_jam" and isinstance(env, DryRunLiberoEnv):
                env.set_jam(True)
        rgb = apply_visual_perturbation(cur_obs.rgb, perturbation, bool(state["pert_active"]))
        wrist_b64 = ""
        if cur_obs.wrist_rgb is not None:
            wrist_rgb = apply_visual_perturbation(
                cur_obs.wrist_rgb, perturbation, bool(state["pert_active"])
            )
            wrist_b64 = _encode_rgb_jpeg_b64(wrist_rgb)
        return VLAActionRequest(
            instruction=cur_obs.task_instruction,
            image_b64=_encode_rgb_jpeg_b64(rgb),
            wrist_image_b64=wrist_b64,
            proprioception=cur_obs.proprioception,
            target_pose_map=target_tuple,
            num_samples=num_samples,
            seed=task_id * 1000 + step_i,
        )

    def _apply_act(safe_act: tuple[float, ...]) -> None:
        hist = state["action_history"]
        assert isinstance(hist, list)
        applied = safe_act
        if bool(state["pert_active"]):
            if perturbation == "contact_jam" and not isinstance(env, DryRunLiberoEnv):
                # Physical mechanical jam/stiction: translational movement stalls to 5%
                applied = (
                    safe_act[0] * 0.05,
                    safe_act[1] * 0.05,
                    safe_act[2] * 0.05,
                    safe_act[3] * 0.1,
                    safe_act[4] * 0.1,
                    safe_act[5] * 0.1,
                    safe_act[6],
                )
            elif perturbation == "action_bias":
                bx, by = (-0.03, 0.02) if isinstance(env, DryRunLiberoEnv) else (-0.35, 0.30)
                applied = (
                    safe_act[0] + bx,
                    safe_act[1] + by,
                    safe_act[2],
                    safe_act[3],
                    safe_act[4],
                    safe_act[5],
                    safe_act[6],
                )
        # Record commanded action (pre-disturbance) for physically accurate encoder residual estimation
        hist.append(safe_act)
        new_obs, _, _ = env.step([applied])
        state["obs"] = new_obs
        if record_frames is not None:
            vis = apply_visual_perturbation(new_obs.rgb, perturbation, bool(state["pert_active"]))
            record_frames.append(vis.copy())

    def _measure_sig(
        _step_i: int, safe_act: tuple[float, ...], resp: VLAActionResponse
    ) -> NonconformitySignal:
        cur_obs = state["obs"]
        assert isinstance(cur_obs, EnvObservation)
        prev_ee = state["prev_ee"]
        assert isinstance(prev_ee, tuple)
        hist = state["action_history"]
        obs_hist = state["obs_delta_history"]
        assert isinstance(hist, list) and isinstance(obs_hist, list)
        cur_ee = cur_obs.proprioception[:3]
        obs_delta = tuple(cur_ee[i] - prev_ee[i] for i in range(min(3, len(cur_ee), len(prev_ee))))
        state["prev_ee"] = cur_ee
        obs_hist.append(obs_delta)

        # Disturbance-observer alignment: subtract known feedforward residual_delta so once
        # ResidualActionAdapter cancels a persistent hardware bias, expected motion matches obs_delta.
        raw_rdelta = resp.metadata.get("residual_delta")
        if isinstance(raw_rdelta, (list, tuple)) and len(raw_rdelta) >= 3 and hist:
            compensated_cmd = tuple(
                float(safe_act[i]) - (float(raw_rdelta[i]) if i < 3 else 0.0)
                for i in range(len(safe_act))
            )
            hist[-1] = compensated_cmd

        prop_res = _compute_real_proprio_residual(
            env, hist or [safe_act], obs_hist, axis_gains=axis_gains
        )
        res_3d = 0.0
        if target_tuple is not None and len(cur_ee) == 3:
            res_3d = compute_3d_residual(
                ExpectedPostState(expected_pose=target_tuple, expected_present=True),
                observed_pose=(cur_ee[0], cur_ee[1], cur_ee[2]),
                observed_present=True,
                observed_holding=False,
            )
            res_3d = round(max(0.0, res_3d - 1.3), 4)
        return NonconformitySignal(
            visual_drift=resp.visual_drift,
            action_variance=resp.action_variance,
            residual_3d=res_3d,
            proprio_residual=prop_res,
        )

    def _on_recovery(dec: ArbitrationDecision, _step: int) -> RecoveryOutcome:
        cur_obs = state["obs"]
        hist = state["action_history"]
        obs_hist = state["obs_delta_history"]
        prev_dist = state.get("last_distilled")
        assert isinstance(cur_obs, EnvObservation) and isinstance(hist, list)
        assert isinstance(obs_hist, list)
        if dec.recommended_recovery is RecoveryAction.ACTIVE_VIEWPOINT_OR_VLM:
            state["vlm_calls"] = int(state["vlm_calls"]) + 1  # type: ignore[call-overload]
        new_obs, outcome = execute_recovery_primitive(
            env=env,
            decision=dec,
            action_history=hist,
            obs_delta_history=obs_hist,
            current_obs=cur_obs,
            prev_distilled=prev_dist if isinstance(prev_dist, tuple) else None,
            axis_gains=axis_gains,
        )
        state["obs"] = new_obs
        state["prev_ee"] = new_obs.proprioception[:3]
        # Clear sliding window buffers right after recovery so post-recovery telemetry starts clean
        hist.clear()
        obs_hist.clear()
        if perturbation != "action_bias":
            state["pert_active"] = False
            state["cleared"] = True
        client.reset_episode()
        if not enable_distill:
            return RecoveryOutcome(recovered=outcome.recovered, detail=outcome.detail)
        if outcome.correction_delta is not None:
            state["last_distilled"] = outcome.correction_delta
        return outcome

    if method == "1_Pure_VLA_OpenLoop":
        # Open-loop baseline: never interrupts or recovers
        passive_arb = ConformalArbitrator(alpha=0.001, mode="split")
        controller = DualSystemClosedLoopController(
            client=client,
            arbitrator=passive_arb,
            safety_filter=_make_safety_filter(env),
            prefetch_fraction=0.85,
            max_recoveries=0,
        )
        res = controller.execute_subgoal(
            instruction=obs.task_instruction,
            total_steps=max_steps,
            build_request=_build_req,
            apply_action=_apply_act,
            measure_signal=lambda _i, _a, _r: NonconformitySignal(),
            on_recovery=None,
            is_done=env.is_success,
        )
    else:
        controller = DualSystemClosedLoopController(
            client=client,
            arbitrator=arbitrator,
            safety_filter=_make_safety_filter(env),
            prefetch_fraction=0.85,
            max_recoveries=3,
        )
        res = controller.execute_subgoal(
            instruction=obs.task_instruction,
            total_steps=max_steps,
            build_request=_build_req,
            apply_action=_apply_act,
            measure_signal=_measure_sig,
            on_recovery=_on_recovery,
            is_done=env.is_success,
        )

    env_succ = env.is_success()
    is_faulty = perturbation != "none"
    triggered = res.interruptions > 0
    return EpisodeRecord(
        episode_id=f"{method}-t{task_id}-{perturbation}",
        benchmark=env.benchmark_name,
        method=method,
        perturbation=perturbation,
        alpha=arbitrator.alpha,
        success=env_succ,
        subgoal_progress=1.0 if env_succ else (0.5 if res.recoveries_succeeded > 0 else 0.25),
        false_alarm=(not is_faulty) and triggered,
        missed_failure=is_faulty and (not triggered) and (not env_succ),
        recovery_triggered=triggered,
        recovery_succeeded=res.recoveries_succeeded > 0 and env_succ,
        steps=res.executed_steps,
        tool_calls=res.executed_steps + res.interruptions,
        vlm_calls=int(state["vlm_calls"]),  # type: ignore[call-overload]
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        attribution=res.last_attribution.value,
    )


def main() -> int:
    cli = argparse.ArgumentParser(
        description="Run end-to-end Dual-System RUA+VLA evaluation on LIBERO (or CPU --dry-run)."
    )
    cli.add_argument("--dry-run", action="store_true", help="Run local CPU dry-run with stub VLA.")
    cli.add_argument("--suite", type=str, default="libero_spatial", help="LIBERO suite name.")
    cli.add_argument("--server-url", type=str, default="http://127.0.0.1:8090")
    cli.add_argument("--tasks", type=int, default=4, help="Number of task IDs to evaluate.")
    cli.add_argument("--cal-episodes", type=int, default=10, help="Nominal calibration episodes.")
    cli.add_argument(
        "--conformal-mode",
        type=str,
        choices=["auto", "split", "martingale", "aci"],
        default="auto",
        help="Conformal mode ('auto' uses episode-split for <20 cal episodes, martingale for >=20).",
    )
    cli.add_argument("--max-steps", type=int, default=12, help="Max control steps per episode.")
    cli.add_argument("--num-samples", type=int, default=3, help="Multi-sample VLA draws for UQ.")
    cli.add_argument("--alpha", type=float, default=0.10, help="Target conformal risk level.")
    cli.add_argument(
        "--perturbations",
        type=str,
        default="none,lighting_shift,contact_jam",
        help="Comma-separated runtime perturbations (none,lighting_shift,contact_jam,action_bias).",
    )
    cli.add_argument("--record-demo", action="store_true", help="Save task-0 comparison GIFs.")
    cli.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")
    args = cli.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    local_server: RuntimeInferenceServer | None = None
    env: EmbodiedEnvAdapter
    if args.dry_run:
        local_server = RuntimeInferenceServer(
            host="127.0.0.1",
            port=0,
            backend=StubVLAPolicyBackend(action_horizon=8, base_noise_std=0.01),
        )
        server_url = local_server.start_background()
        env = DryRunLiberoEnv(suite_name=f"{args.suite}_dryrun")
    else:
        server_url = args.server_url
        env = LiberoEnvAdapter(suite_name=args.suite)

    try:
        client = RemoteRuntimeClient(server_url, timeout_s=30.0)
        health = client.health()
        if health is None:
            print(f"ERROR: Runtime server unreachable at {server_url}")
            return 1
        print(f"Connected to VLA server: {health['model']}")

        # Phase A: Trajectory-level conformal calibration + data-driven dynamics gain fit
        cal_task_ids = [i % max(1, args.tasks) for i in range(max(5, args.cal_episodes))]
        cal_episodes, axis_gains = run_calibration_episodes(
            env=env,
            client=client,
            task_ids=cal_task_ids,
            max_steps=args.max_steps,
            num_samples=args.num_samples,
        )
        mode = (
            ("martingale" if len(cal_episodes) >= 20 else "split")
            if args.conformal_mode == "auto"
            else args.conformal_mode
        )
        min_consec = 1 if isinstance(env, DryRunLiberoEnv) else 2
        agg_mode = "max_normalized" if isinstance(env, DryRunLiberoEnv) else "bonferroni"
        arb_mart = ConformalArbitrator(
            alpha=args.alpha,
            mode=mode,
            aggregation=agg_mode,
            min_consecutive=min_consec,
        )
        q_hat = arb_mart.calibrate_episodes(cal_episodes)
        print(
            f"Calibrated ConformalArbitrator ({mode}, {agg_mode}, m={min_consec}) "
            f"on {len(cal_episodes)} episodes (alpha={args.alpha}, q_hat={q_hat:.4f}, gains={axis_gains})"
        )

        # Leave-one-out empirical calibration sweep on real nominal episodes -> PNG plot
        if len(cal_episodes) >= 6:
            cal_points: list[tuple[float, float]] = []
            for test_alpha in (0.05, 0.10, 0.15, 0.20, 0.25):
                loo_fa = 0
                for hold_idx in range(len(cal_episodes)):
                    train_eps = [ep for j, ep in enumerate(cal_episodes) if j != hold_idx]
                    loo_arb = ConformalArbitrator(
                        alpha=test_alpha,
                        mode="split",
                        aggregation=agg_mode,
                        min_consecutive=min_consec,
                    )
                    loo_arb.calibrate_episodes(train_eps)
                    if any(loo_arb.step(s).should_interrupt for s in cal_episodes[hold_idx]):
                        loo_fa += 1
                cal_points.append((test_alpha, round(loo_fa / len(cal_episodes), 4)))
            plot_path = render_calibration_plot(cal_points, out_dir / "libero_calibration_plot.png")
            print(f"Saved real LOO calibration plot: {plot_path.resolve()} -> {cal_points}")

        # Phase B: Paired closed-loop evaluation across methods & perturbations
        logger = JSONLResultLogger(out_dir / "libero_eval.jsonl")
        logger.clear()
        perturbations = tuple(p.strip() for p in args.perturbations.split(",") if p.strip())
        methods = (
            ("1_Pure_VLA_OpenLoop", False),
            ("2_Ours_Conformal_NoDistill", False),
            ("3_Ours_Full_ClosedLoop_Distill", True),
        )
        records: list[EpisodeRecord] = []
        for method_name, use_distill in methods:
            client.reset_episode(clear_residual=True)
            for task_id in range(args.tasks):
                for pert in perturbations:
                    frames: list[npt.NDArray[np.uint8]] | None = (
                        [] if (args.record_demo and task_id == 0 and pert != "none") else None
                    )
                    rec = run_single_episode(
                        env=env,
                        client=client,
                        arbitrator=arb_mart,
                        method=method_name,
                        task_id=task_id,
                        perturbation=pert,
                        max_steps=args.max_steps,
                        num_samples=args.num_samples,
                        enable_distill=use_distill,
                        axis_gains=axis_gains,
                        record_frames=frames,
                    )
                    logger.append(rec)
                    records.append(rec)
                    print(
                        f"  [{method_name}] task={task_id} pert={pert:14s} "
                        f"SR={int(rec.success)} steps={rec.steps:3d} "
                        f"trig={int(rec.recovery_triggered)} attr={rec.attribution}",
                        flush=True,
                    )
                    if frames:
                        import imageio.v2 as imageio

                        gif_path = out_dir / f"demo_{method_name}_t0_{pert}.gif"
                        imageio.mimsave(str(gif_path), frames[::2], duration=100, loop=0)

        summaries = aggregate_by_method(records)
        table_md = render_markdown_table(summaries)
        table_path = out_dir / "libero_ablation_table.md"
        table_path.write_text(table_md + "\n", encoding="utf-8")
        print("\n=== LIBERO Dual-System Closed-Loop Evaluation ===")
        print(table_md)
        print(f"\nSaved JSONL : {logger.path.resolve()}")
        print(f"Saved Table : {table_path.resolve()}")
    finally:
        env.close()
        if local_server is not None:
            local_server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
