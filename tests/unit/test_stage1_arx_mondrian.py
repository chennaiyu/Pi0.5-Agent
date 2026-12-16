from __future__ import annotations

import math
import random
import sys
from pathlib import Path

from pi05_agent_runtime.residual_adapter import RecoveryDemo

from pi05_agent_application import (
    ARXDynamicsObserver,
    ConformalArbitrator,
    FailureAttribution,
    NonconformitySignal,
)
from pi05_agent_runtime import (
    RecoveryDistillRequest,
    RemoteRuntimeClient,
    ResidualActionAdapter,
    ResidualFeedbackRequest,
    RuntimeInferenceServer,
    StubVLAPolicyBackend,
    VLAActionRequest,
)


def _simulate_lagged_plant(
    cmds: list[tuple[float, float, float]],
    *,
    gain: tuple[float, float, float] = (0.012, 0.012, 0.012),
    bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    z_contact_noise: float = 0.0025,
    rng: random.Random,
) -> list[tuple[float, float, float]]:
    """Simulate a 2-step lagged robot arm (0.2*u[t-1] + 0.8*u[t-2]) with realistic Z-axis contact noise."""
    obs_ds: list[tuple[float, float, float]] = []
    for t in range(len(cmds)):
        u1 = cmds[t - 1] if t >= 1 else (0.0, 0.0, 0.0)
        u2 = cmds[t - 2] if t >= 2 else (0.0, 0.0, 0.0)
        dx = gain[0] * (0.2 * (u1[0] * scale + bias[0]) + 0.8 * (u2[0] * scale + bias[0]))
        dy = gain[1] * (0.2 * (u1[1] * scale + bias[1]) + 0.8 * (u2[1] * scale + bias[1]))
        dz = gain[2] * (0.2 * (u1[2] * scale + bias[2]) + 0.8 * (u2[2] * scale + bias[2]))
        dx += rng.gauss(0.0, 0.00025)
        dy += rng.gauss(0.0, 0.00025)
        dz += rng.gauss(0.0, z_contact_noise)
        obs_ds.append((dx, dy, dz))
    return obs_ds


def test_arx_observer_learns_lagged_dynamics_and_inverts_persistent_bias() -> None:
    rng = random.Random(101)
    cal_cmds: list[list[tuple[float, float, float]]] = []
    cal_obs: list[list[tuple[float, float, float]]] = []
    for ep in range(8):
        ep_cmds = [
            (
                math.sin(0.25 * t + ep),
                math.cos(0.20 * t - ep),
                -0.6 * math.sin(0.15 * t + 0.3 * ep),
            )
            for t in range(40)
        ]
        cal_cmds.append(ep_cmds)
        cal_obs.append(_simulate_lagged_plant(ep_cmds, rng=rng))

    obs = ARXDynamicsObserver(lag_order=3, window_size=6)
    dc = obs.fit(cal_cmds, cal_obs)
    assert obs.is_fitted
    # Automatically recovers ~0.012 DC gain on all 3 axes without any hardcoded lag constant
    for ax in range(3):
        assert 0.010 <= float(dc[ax, ax]) <= 0.014

    # Evaluate persistent actuator bias (-0.35, +0.30, 0.0) on a fresh trajectory
    test_cmds = [(0.8 * math.cos(0.12 * t), 0.6 * math.sin(0.12 * t), -0.4) for t in range(25)]
    nom_obs = _simulate_lagged_plant(test_cmds, rng=rng)
    bias_obs = _simulate_lagged_plant(test_cmds, bias=(-0.35, 0.30, 0.0), rng=rng)

    nom_score = obs.innovation_score(test_cmds, nom_obs)
    bias_score = obs.innovation_score(test_cmds, bias_obs)
    assert bias_score > max(4.0, 3.0 * nom_score)

    est = obs.estimate_disturbance(test_cmds, bias_obs)
    assert est is not None
    assert est.kind == "bias"
    # Counter-bias must closely invert (-0.35, +0.30, 0.0) -> (+0.35, -0.30, 0.0)
    assert abs(est.counter_bias[0] - 0.35) < 0.08
    assert abs(est.counter_bias[1] - (-0.30)) < 0.08
    assert abs(est.counter_bias[2]) < 0.12


def test_arx_observer_identifies_multiplicative_gain_drop_and_damping() -> None:
    rng = random.Random(202)
    cal_cmds: list[list[tuple[float, float, float]]] = []
    cal_obs: list[list[tuple[float, float, float]]] = []
    for ep in range(8):
        ep_cmds = [
            (math.sin(0.22 * t + ep), math.cos(0.18 * t + ep), 0.5 * math.sin(0.3 * t))
            for t in range(40)
        ]
        cal_cmds.append(ep_cmds)
        cal_obs.append(_simulate_lagged_plant(ep_cmds, z_contact_noise=0.0004, rng=rng))

    obs = ARXDynamicsObserver(lag_order=3, window_size=6)
    obs.fit(cal_cmds, cal_obs)

    # Persistent 0.60x actuator gain drop (needs ~1.67x counter_scale)
    test_cmds = [(0.9, 0.45, -0.35) for _ in range(20)]
    damped_obs = _simulate_lagged_plant(
        test_cmds, scale=0.60, z_contact_noise=0.0004, rng=rng
    )
    est = obs.estimate_disturbance(test_cmds, damped_obs)
    assert est is not None
    assert est.kind == "gain"
    assert 1.35 <= est.counter_scale[0] <= 1.90
    assert 1.35 <= est.counter_scale[1] <= 1.90


def test_mondrian_conformal_isolates_heterogeneous_task_thresholds() -> None:
    rng = random.Random(303)
    # Task A: low-contact tabletop task (nominal proprio ~ 0.40)
    task_a_eps = [
        [
            NonconformitySignal(
                visual_drift=0.002,
                action_variance=0.0002,
                proprio_residual=max(0.0, rng.gauss(0.40, 0.08)),
            )
            for _ in range(12)
        ]
        for _ in range(6)
    ]
    # Task B: high-contact drawer/stove task (nominal proprio spikes up to 3.8!)
    task_b_eps = [
        [
            NonconformitySignal(
                visual_drift=0.002,
                action_variance=0.0002,
                proprio_residual=3.8 if step_i in (5, 6) else max(0.0, rng.gauss(0.80, 0.25)),
            )
            for step_i in range(12)
        ]
        for _ in range(6)
    ]

    arb_global = ConformalArbitrator(
        alpha=0.10, mode="split", aggregation="bonferroni", min_consecutive=2
    )
    arb_global.calibrate_episodes(task_a_eps + task_b_eps)

    arb_mondrian = ConformalArbitrator(
        alpha=0.10, mode="split", aggregation="bonferroni", min_consecutive=2
    )
    arb_mondrian.calibrate_mondrian_episodes({"task_0": task_a_eps, "task_1": task_b_eps})
    assert arb_mondrian.mondrian_groups == ("task_0", "task_1")

    # Moderate action_bias fault (proprio = 1.6) on Task A:
    # Global arbitrator is blinded by Task B's 3.8 contact spike; Mondrian catches it cleanly!
    fault = NonconformitySignal(visual_drift=0.002, action_variance=0.0002, proprio_residual=1.6)
    arb_global.reset_episode()
    arb_mondrian.reset_episode()
    g_decs = [arb_global.step(fault) for _ in range(2)]
    m_decs = [arb_mondrian.step(fault, group="task_0") for _ in range(2)]
    assert g_decs[-1].should_interrupt is False
    assert m_decs[-1].should_interrupt is True
    assert m_decs[-1].attribution is FailureAttribution.CONTACT_OR_PROPRIO_FAULT

    # Meanwhile Task B's normal 2.5 contact stays quiet under Task B's Mondrian stratum
    normal_b = NonconformitySignal(visual_drift=0.002, action_variance=0.0002, proprio_residual=2.5)
    arb_mondrian.reset_episode()
    b_decs = [arb_mondrian.step(normal_b, group="task_1") for _ in range(2)]
    assert b_decs[-1].should_interrupt is False


def test_affine_residual_adapter_scale_and_bias_with_gripper_protection_and_rollback() -> None:
    adapter = ResidualActionAdapter(action_dim=7, max_delta_norm=0.6, ramp_samples=1)
    adapter.record_recovery(
        RecoveryDemo(
            context_key="pick black bowl",
            feature=(0.1, 0.2, 0.8),
            action_delta=(0.30, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0),
            action_scale=(1.50, 1.50, 1.50, 1.0, 1.0, 1.0, 9.9),  # gripper must stay 1.0!
        )
    )
    scale = adapter.predict_scale("pick black bowl")
    assert abs(scale[0] - 1.5) < 1e-4
    assert scale[6] == 1.0

    base_chunk = ((0.4, -0.2, -0.5, 0.0, 0.0, 0.0, -1.0),)
    adapted = adapter.apply_to_chunk("pick black bowl", (0.1, 0.2, 0.8), base_chunk)
    assert abs(adapted[0][0] - (0.4 * 1.5 + 0.30)) < 1e-4
    assert abs(adapted[0][1] - (-0.2 * 1.5 - 0.25)) < 1e-4
    assert adapted[0][6] == -1.0  # Discrete gripper strictly untouched

    # Verify HTTP round-trip + safe conformal rollback zeroes delta AND resets scale -> 1.0
    server = RuntimeInferenceServer(
        host="127.0.0.1",
        port=0,
        backend=StubVLAPolicyBackend(action_horizon=4, base_noise_std=0.0),
        residual_adapter=ResidualActionAdapter(action_dim=7, max_delta_norm=0.6, ramp_samples=1),
    )
    url = server.start_background()
    try:
        client = RemoteRuntimeClient(url, timeout_s=3.0)
        dist = client.distill_recovery(
            RecoveryDistillRequest(
                context_key="pick black bowl",
                feature=(0.1, 0.2, 0.8),
                action_delta=(0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                action_scale=(1.60, 1.60, 1.60, 1.0, 1.0, 1.0, 1.0),
            )
        )
        assert dist is not None and dist["ok"] is True
        r1 = client.predict_vla_action(
            VLAActionRequest(instruction="pick black bowl", proprioception=(0.1, 0.2, 0.8))
        )
        assert r1.ok and r1.metadata.get("residual_scale", [1.0])[0] == 1.6

        # Negative conformal feedback rolls back trust to 0 -> scale returns to 1.0
        client.report_residual_feedback(
            ResidualFeedbackRequest(context_key="pick black bowl", improved=False)
        )
        client.report_residual_feedback(
            ResidualFeedbackRequest(context_key="pick black bowl", improved=False)
        )
        r2 = client.predict_vla_action(
            VLAActionRequest(instruction="pick black bowl", proprioception=(0.1, 0.2, 0.8))
        )
        assert r2.ok and "residual_scale" not in r2.metadata
    finally:
        server.stop()


def test_honest_persistent_dryrun_rescues_bias_gain_damping_and_transfers_across_episodes() -> None:
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_libero_dual_system as runner

    server = RuntimeInferenceServer(
        host="127.0.0.1",
        port=0,
        backend=StubVLAPolicyBackend(action_horizon=8, base_noise_std=0.002),
        residual_adapter=ResidualActionAdapter(action_dim=7, max_delta_norm=0.12, ramp_samples=1),
    )
    url = server.start_background()
    try:
        client = RemoteRuntimeClient(url, timeout_s=5.0)
        env = runner.DryRunLiberoEnv()
        grouped_cal, observer = runner.run_mondrian_calibration(
            env=env,
            client=client,
            task_ids=[0, 1],
            cal_init_states=3,
            max_steps=16,
            num_samples=2,
        )
        arb = ConformalArbitrator(
            alpha=0.10, mode="split", aggregation="bonferroni", min_consecutive=1
        )
        arb.calibrate_mondrian_episodes(grouped_cal, min_group_episodes=3)

        # Persistent action_bias (NEVER turned off!): Pure VLA fails, Ours Ep 1 adapts & Ep 2 transfers!
        pure_bias = runner.run_single_episode(
            env=env,
            client=client,
            arbitrator=arb,
            observer=observer,
            method="1_Pure_VLA_OpenLoop",
            task_id=0,
            init_state_idx=5,
            ep_seq_idx=1,
            perturbation="action_bias",
            max_steps=18,
            num_samples=2,
            enable_distill=False,
        )
        shared_adapt: dict[str, object] = {}
        ours_ep1 = runner.run_single_episode(
            env=env,
            client=client,
            arbitrator=arb,
            observer=observer,
            method="4_Ours_Mondrian_ARX_Distill",
            task_id=0,
            init_state_idx=5,
            ep_seq_idx=1,
            perturbation="action_bias",
            max_steps=18,
            num_samples=2,
            enable_distill=True,
            clear_residual_before=True,
            shared_adaptation_state=shared_adapt,
        )
        ours_ep2 = runner.run_single_episode(
            env=env,
            client=client,
            arbitrator=arb,
            observer=observer,
            method="4_Ours_Mondrian_ARX_Distill",
            task_id=0,
            init_state_idx=6,
            ep_seq_idx=2,
            perturbation="action_bias",
            max_steps=18,
            num_samples=2,
            enable_distill=True,
            clear_residual_before=False,
            shared_adaptation_state=shared_adapt,
        )
        assert pure_bias.success is False
        assert ours_ep1.recovery_triggered is True
        assert ours_ep1.success is True
        # Episode 2 starts with the distilled counter-bias already active -> succeeds cleanly!
        assert ours_ep2.success is True
        assert ours_ep2.recovery_triggered is False
    finally:
        server.stop()
