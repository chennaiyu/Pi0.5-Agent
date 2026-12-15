import random
from pathlib import Path

import pytest
from pi05_agent_application.conformal_arbitrator import (
    ConformalArbitrator,
    ExpectedPostState,
    FailureAttribution,
    NonconformitySignal,
    RecoveryAction,
    compute_3d_residual,
)
from pi05_agent_benchmarks.env_adapter import LiberoEnvAdapter, RoboCasaEnvAdapter
from pi05_agent_benchmarks.metrics import (
    EpisodeRecord,
    JSONLResultLogger,
    aggregate_by_method,
    render_calibration_plot,
    render_markdown_table,
)
from pi05_agent_runtime.client import RemoteRuntimeClient
from pi05_agent_runtime.protocol import VLAActionRequest
from pi05_agent_runtime.server import RuntimeInferenceServer, StubVLAPolicyBackend


def test_conformal_martingale_controls_false_alarm_and_attributes_failures() -> None:
    rng = random.Random(7)
    cal = [
        NonconformitySignal(
            visual_drift=max(0.0, rng.gauss(0.03, 0.01)),
            action_variance=max(0.0, rng.gauss(0.005, 0.002)),
            residual_3d=max(0.0, rng.gauss(0.10, 0.04)),
        )
        for _ in range(100)
    ]

    arb = ConformalArbitrator(alpha=0.10, mode="martingale")
    arb.calibrate(cal)
    assert arb.is_calibrated

    # Nominal false alarm rate stays near/below alpha over 100 fresh trajectories
    false_alarms = 0
    for _ in range(100):
        arb.reset_episode()
        for _ in range(6):
            sig = NonconformitySignal(
                visual_drift=max(0.0, rng.gauss(0.03, 0.01)),
                action_variance=max(0.0, rng.gauss(0.005, 0.002)),
                residual_3d=max(0.0, rng.gauss(0.10, 0.04)),
            )
            if arb.step(sig).should_interrupt:
                false_alarms += 1
                break
    assert false_alarms / 100.0 <= 0.14

    # 3D mismatch perturbation triggers interrupt with TOPOLOGY_OR_3D_MISMATCH attribution
    arb.reset_episode()
    res_3d = compute_3d_residual(
        ExpectedPostState(expected_pose=(2.6, 2.4, 0.8), expected_present=True),
        observed_pose=(2.6, 2.4, 0.8),
        observed_present=False,
        observed_holding=False,
    )
    assert res_3d >= 1.5
    decision = None
    for _ in range(4):
        decision = arb.step(NonconformitySignal(visual_drift=0.03, action_variance=0.005, residual_3d=res_3d))
        if decision.should_interrupt:
            break
    assert decision is not None and decision.should_interrupt
    assert decision.attribution is FailureAttribution.TOPOLOGY_OR_3D_MISMATCH
    assert decision.recommended_recovery is RecoveryAction.INVALIDATE_MEMORY_AND_REPLAN

    # Action variance spike attributes to TRAJECTORY_INSTABILITY
    arb.reset_episode()
    dec_act = None
    for _ in range(4):
        dec_act = arb.step(NonconformitySignal(visual_drift=0.03, action_variance=0.06, residual_3d=0.1))
        if dec_act.should_interrupt:
            break
    assert dec_act is not None and dec_act.should_interrupt
    assert dec_act.attribution is FailureAttribution.TRAJECTORY_INSTABILITY
    assert dec_act.recommended_recovery is RecoveryAction.BACKTRACK_AND_RESET_VLA


def test_runtime_server_returns_multi_sample_action_variance_and_drift() -> None:
    backend = StubVLAPolicyBackend(action_horizon=6, base_noise_std=0.05, visual_drift=0.18)
    server = RuntimeInferenceServer(host="127.0.0.1", port=0, backend=backend)
    url = server.start_background()
    try:
        client = RemoteRuntimeClient(url, timeout_s=2.0)
        resp = client.predict_vla_action(
            VLAActionRequest(instruction="pick cup", num_samples=4, seed=123)
        )
        assert resp.ok
        assert resp.action_variance > 0.0005
        assert resp.visual_drift == pytest.approx(0.18)
        assert resp.metadata["num_samples"] == 4
    finally:
        server.stop()


def test_jsonl_metrics_markdown_table_and_calibration_plot(tmp_path: Path) -> None:
    logger = JSONLResultLogger(tmp_path / "episodes.jsonl")
    logger.append(
        EpisodeRecord(
            episode_id="e1",
            benchmark="libero_pro",
            method="Ours",
            perturbation="visual_shift",
            alpha=0.10,
            success=True,
            subgoal_progress=1.0,
            recovery_triggered=True,
            recovery_succeeded=True,
            steps=6,
            tool_calls=8,
            vlm_calls=1,
            latency_ms=420.0,
            attribution="PERCEPTION_SHIFT",
        )
    )
    loaded = logger.read_all()
    assert len(loaded) == 1
    summaries = aggregate_by_method(loaded)
    assert summaries[0].success_rate == 1.0
    assert summaries[0].recovery_rate == 1.0

    md = render_markdown_table(summaries)
    assert "| Ours |" in md

    png = render_calibration_plot([(0.05, 0.04), (0.10, 0.08), (0.20, 0.16)], tmp_path / "cal.png")
    assert png.exists() and png.stat().st_size > 1000


def test_benchmark_adapters_report_clear_install_hint_when_optional_sim_missing() -> None:
    libero = LiberoEnvAdapter(suite_name="libero_10")
    assert libero.benchmark_name == "libero"
    with pytest.raises(RuntimeError, match="LIBERO"):
        libero.reset(0)

    robocasa = RoboCasaEnvAdapter(env_name="PnPCounterToCab")
    assert robocasa.benchmark_name == "robocasa"
    with pytest.raises(RuntimeError, match="RoboCasa"):
        robocasa.reset(0)
