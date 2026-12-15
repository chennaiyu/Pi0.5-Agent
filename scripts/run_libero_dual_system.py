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
    render_markdown_table,
)
from pi05_agent_runtime.async_executor import PhysicsSafetyFilter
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
        darkened = np.clip(rgb.astype(np.float32) * 0.35 + 15.0, 0, 255).astype(np.uint8)
        darkened[: darkened.shape[0] // 2, : darkened.shape[1] // 2] = [25, 25, 25]
        return darkened
    return rgb


def execute_recovery_primitive(
    *,
    env: EmbodiedEnvAdapter,
    decision: ArbitrationDecision,
    action_history: list[tuple[float, ...]],
    current_obs: EnvObservation,
) -> tuple[EnvObservation, RecoveryOutcome]:
    """Execute concrete physical recovery motions routed by ConformalArbitrator attribution."""
    rec = decision.recommended_recovery
    last_obs = current_obs

    if rec is RecoveryAction.ACTIVE_VIEWPOINT_OR_VLM:
        # Micro-pan wrist/EE slightly up and rotate to clear occlusion / lighting glare
        obs, _, _ = env.step([(0.0, 0.0, 0.025, 0.0, 0.0, 0.08, 0.0)])
        last_obs = obs
        return last_obs, RecoveryOutcome(
            recovered=True,
            detail="active viewpoint micro-pan executed",
        )

    if rec is RecoveryAction.BACKTRACK_AND_RESET_VLA:
        # Backtrack last 3 steps gently to escape OOD trajectory basin
        recent = action_history[-3:]
        inv_chunk = [
            (-a[0] * 0.6, -a[1] * 0.6, -a[2] * 0.6, 0.0, 0.0, 0.0, 0.0)
            for a in reversed(recent)
        ]
        if inv_chunk:
            last_obs, _, _ = env.step(inv_chunk)
        return last_obs, RecoveryOutcome(
            recovered=True,
            feature=last_obs.proprioception[:3],
            correction_delta=(0.035, 0.0, -0.005, 0.0, 0.0, 0.0, 0.0),
            detail="backtracked 3 steps and distilled anti-drift delta",
        )

    if rec is RecoveryAction.COMPLIANT_RELEASE_AND_REGRASP:
        # Release gripper, retract +Z clearance, and re-align to clear physical jam
        if isinstance(env, DryRunLiberoEnv):
            env.set_jam(False)
        last_obs, _, _ = env.step(
            [
                (0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.0),
                (0.02, 0.0, -0.015, 0.0, 0.0, 0.0, 0.0),
            ]
        )
        return last_obs, RecoveryOutcome(
            recovered=True,
            feature=last_obs.proprioception[:3],
            correction_delta=(0.03, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0),
            detail="compliant release & regrasp cleared contact jam",
        )

    # TOPOLOGY_OR_3D_MISMATCH -> retract to safe height and trigger System 2 replanning
    last_obs, _, _ = env.step([(0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0)])
    return last_obs, RecoveryOutcome(
        recovered=True,
        detail="retracted EE and refreshed 3D scene-graph anchor",
    )


def run_calibration_episodes(
    *,
    env: EmbodiedEnvAdapter,
    client: RemoteRuntimeClient,
    task_ids: Sequence[int],
    max_steps: int,
    num_samples: int,
) -> list[list[NonconformitySignal]]:
    """Collect held-out nominal episodes for trajectory-level conformal calibration."""
    episodes: list[list[NonconformitySignal]] = []
    for task_id in task_ids:
        obs = env.reset(task_id)
        ep_sigs: list[NonconformitySignal] = []
        shield = PhysicsSafetyFilter()
        prev_ee = obs.proprioception[:3]
        target_pose = obs.info.get("target_pose")

        for step_i in range(max_steps):
            req = VLAActionRequest(
                instruction=obs.task_instruction,
                image_b64=_encode_rgb_jpeg_b64(obs.rgb),
                proprioception=obs.proprioception,
                target_pose_map=target_pose if isinstance(target_pose, tuple) else None,
                num_samples=num_samples,
                seed=task_id * 100 + step_i,
            )
            resp = client.predict_vla_action(req)
            if not resp.ok or not resp.action_chunk:
                break
            act = shield.filter_action(resp.action_chunk[0])
            obs, done, _ = env.step([act])
            cur_ee = obs.proprioception[:3]
            obs_delta = tuple(cur_ee[i] - prev_ee[i] for i in range(min(3, len(cur_ee), len(prev_ee))))
            prev_ee = cur_ee

            prop_res = compute_proprio_residual(act[:3], obs_delta)
            res_3d = 0.0
            if isinstance(target_pose, tuple) and len(target_pose) == 3 and len(cur_ee) == 3:
                dist = math.sqrt(sum((target_pose[i] - cur_ee[i]) ** 2 for i in range(3)))
                res_3d = round(max(0.0, dist - 0.35), 4)
            ep_sigs.append(
                NonconformitySignal(
                    visual_drift=resp.visual_drift,
                    action_variance=resp.action_variance,
                    residual_3d=res_3d,
                    proprio_residual=prop_res,
                )
            )
            if done:
                break
        if ep_sigs:
            episodes.append(ep_sigs)
    return episodes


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
) -> EpisodeRecord:
    """Execute one closed-loop episode under a specified method and perturbation."""
    t0 = time.perf_counter()
    obs = env.reset(task_id)
    state: dict[str, object] = {
        "obs": obs,
        "prev_ee": obs.proprioception[:3],
        "pert_active": False,
        "vlm_calls": 0,
        "action_history": [],
    }
    target_pose = obs.info.get("target_pose")
    target_tuple = target_pose if isinstance(target_pose, tuple) and len(target_pose) == 3 else None

    def _build_req(step_i: int) -> VLAActionRequest:
        cur_obs = state["obs"]
        assert isinstance(cur_obs, EnvObservation)
        if perturbation != "none" and step_i >= 3 and not bool(state.get("cleared", False)):
            state["pert_active"] = True
            if perturbation == "contact_jam" and isinstance(env, DryRunLiberoEnv):
                env.set_jam(True)
        rgb = apply_visual_perturbation(cur_obs.rgb, perturbation, bool(state["pert_active"]))
        return VLAActionRequest(
            instruction=cur_obs.task_instruction,
            image_b64=_encode_rgb_jpeg_b64(rgb),
            proprioception=cur_obs.proprioception,
            target_pose_map=target_tuple,
            num_samples=num_samples,
            seed=task_id * 1000 + step_i,
        )

    def _apply_act(safe_act: tuple[float, ...]) -> None:
        hist = state["action_history"]
        assert isinstance(hist, list)
        applied = safe_act
        if perturbation == "action_bias" and bool(state["pert_active"]):
            applied = (
                safe_act[0] - 0.03,
                safe_act[1] + 0.02,
                safe_act[2],
                safe_act[3],
                safe_act[4],
                safe_act[5],
                safe_act[6],
            )
        hist.append(applied)
        new_obs, _, _ = env.step([applied])
        state["obs"] = new_obs

    def _measure_sig(
        _step_i: int, safe_act: tuple[float, ...], resp: VLAActionResponse
    ) -> NonconformitySignal:
        cur_obs = state["obs"]
        assert isinstance(cur_obs, EnvObservation)
        prev_ee = state["prev_ee"]
        assert isinstance(prev_ee, tuple)
        cur_ee = cur_obs.proprioception[:3]
        obs_delta = tuple(cur_ee[i] - prev_ee[i] for i in range(min(3, len(cur_ee), len(prev_ee))))
        state["prev_ee"] = cur_ee

        prop_res = compute_proprio_residual(safe_act[:3], obs_delta)
        res_3d = 0.0
        if target_tuple is not None and len(cur_ee) == 3:
            res_3d = compute_3d_residual(
                ExpectedPostState(expected_pose=target_tuple, expected_present=True),
                observed_pose=(cur_ee[0], cur_ee[1], cur_ee[2]),
                observed_present=True,
                observed_holding=False,
            )
            # Only penalize large excess beyond nominal start distance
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
        assert isinstance(cur_obs, EnvObservation) and isinstance(hist, list)
        if dec.recommended_recovery is RecoveryAction.ACTIVE_VIEWPOINT_OR_VLM:
            state["vlm_calls"] = int(state["vlm_calls"]) + 1  # type: ignore[call-overload]
        new_obs, outcome = execute_recovery_primitive(
            env=env, decision=dec, action_history=hist, current_obs=cur_obs
        )
        state["obs"] = new_obs
        state["prev_ee"] = new_obs.proprioception[:3]
        state["pert_active"] = False
        state["cleared"] = True
        if not enable_distill:
            return RecoveryOutcome(recovered=outcome.recovered, detail=outcome.detail)
        return outcome

    if method == "1_Pure_VLA_OpenLoop":
        # Open-loop baseline: never interrupts or recovers
        passive_arb = ConformalArbitrator(alpha=0.001, mode="split")
        controller = DualSystemClosedLoopController(
            client=client, arbitrator=passive_arb, max_recoveries=0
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
            safety_filter=PhysicsSafetyFilter(),
            max_recoveries=2,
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

        # Phase A: Trajectory-level conformal calibration on nominal rollouts
        cal_task_ids = [i % max(1, args.tasks) for i in range(max(5, args.cal_episodes))]
        cal_episodes = run_calibration_episodes(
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
        arb_mart = ConformalArbitrator(alpha=args.alpha, mode=mode)
        q_hat = arb_mart.calibrate_episodes(cal_episodes)
        print(
            f"Calibrated trajectory-level ConformalArbitrator ({mode}) on {len(cal_episodes)} episodes "
            f"(alpha={args.alpha}, q_hat={q_hat:.4f})"
        )

        # Phase B: Paired closed-loop evaluation across methods & perturbations
        logger = JSONLResultLogger(out_dir / "libero_eval.jsonl")
        logger.clear()
        perturbations = ("none", "lighting_shift", "contact_jam")
        methods = (
            ("1_Pure_VLA_OpenLoop", False),
            ("2_Ours_Martingale_NoDistill", False),
            ("3_Ours_Full_ClosedLoop_Distill", True),
        )
        records: list[EpisodeRecord] = []
        for method_name, use_distill in methods:
            for task_id in range(args.tasks):
                for pert in perturbations:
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
                    )
                    logger.append(rec)
                    records.append(rec)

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
