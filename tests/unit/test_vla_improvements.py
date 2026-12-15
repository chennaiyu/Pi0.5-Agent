from __future__ import annotations

import math
import random
import time

from pi05_agent_application.conformal_arbitrator import (
    ConformalArbitrator,
    DecisionCriticalScorer,
    FailureAttribution,
    NonconformitySignal,
)
from pi05_agent_runtime.async_executor import AsyncChunkExecutor, PhysicsSafetyFilter
from pi05_agent_runtime.client import RemoteRuntimeClient
from pi05_agent_runtime.protocol import RecoveryDistillRequest, VLAActionRequest, VLAActionResponse
from pi05_agent_runtime.residual_adapter import RecoveryDemo, ResidualActionAdapter
from pi05_agent_runtime.server import RuntimeInferenceServer, StubVLAPolicyBackend


def test_decision_critical_scorer_and_held_out_calibration() -> None:
    rng = random.Random(7)
    train_nom = [
        NonconformitySignal(
            visual_drift=max(0.0, rng.gauss(0.03, 0.01)),
            action_variance=max(0.0, rng.gauss(0.008, 0.002)),
            residual_3d=max(0.0, rng.gauss(0.10, 0.03)),
        )
        for _ in range(60)
    ]
    # Failures heavily driven by action_variance (decision-critical contact dispersion) & 3D residual
    train_fail = [
        NonconformitySignal(
            visual_drift=max(0.0, rng.gauss(0.04, 0.01)),
            action_variance=max(0.0, rng.gauss(0.06, 0.01)),
            residual_3d=max(0.0, rng.gauss(1.2, 0.2)),
        )
        for _ in range(40)
    ]
    cal_nom = [
        NonconformitySignal(
            visual_drift=max(0.0, rng.gauss(0.03, 0.01)),
            action_variance=max(0.0, rng.gauss(0.008, 0.002)),
            residual_3d=max(0.0, rng.gauss(0.10, 0.03)),
        )
        for _ in range(100)
    ]

    scorer = DecisionCriticalScorer(criticality_gamma=2.5)
    arb = ConformalArbitrator(alpha=0.10, mode="martingale", scorer=scorer)
    q_hat = arb.fit_scorer_and_calibrate(
        train_nominal=train_nom,
        train_failures=train_fail,
        calibration_nominal=cal_nom,
    )

    assert scorer.is_fitted
    assert q_hat > 0.0
    # Normalized weights stay strictly positive and average to 1.0 (sum == 3.0)
    assert all(w > 0.0 for w in scorer.weights)
    assert abs(sum(scorer.weights) - 3.0) < 1e-2

    # Verify held-out empirical false-alarm control on fresh nominal rollouts
    false_alarms = 0
    for _ in range(80):
        arb.reset_episode()
        for _ in range(6):
            sig = NonconformitySignal(
                visual_drift=max(0.0, rng.gauss(0.03, 0.01)),
                action_variance=max(0.0, rng.gauss(0.008, 0.002)),
                residual_3d=max(0.0, rng.gauss(0.10, 0.03)),
            )
            if arb.step(sig).should_interrupt:
                false_alarms += 1
                break
    assert false_alarms / 80 <= 0.16

    # Faulty trajectory triggers rapidly with expected attribution
    arb.reset_episode()
    interrupted = False
    last_attr = FailureAttribution.NONE
    for _ in range(4):
        dec = arb.step(NonconformitySignal(visual_drift=0.03, action_variance=0.08, residual_3d=0.10))
        if dec.should_interrupt:
            interrupted = True
            last_attr = dec.attribution
            break
    assert interrupted is True
    assert last_attr is FailureAttribution.TRAJECTORY_INSTABILITY


def test_residual_action_adapter_zero_forgetting_and_adaptation() -> None:
    adapter = ResidualActionAdapter(action_dim=7, max_delta_norm=0.10, ramp_samples=3)

    # Zero degradation on unseen context
    assert adapter.gate_beta("pick red_cup") == 0.0
    assert adapter.predict_delta("pick red_cup", (0.2, 0.1, 0.7)) == (0.0,) * 7

    # Distill 3 recovery demonstrations for "pick red_cup"
    for offset in (0.0, 0.01, -0.01):
        adapter.record_recovery(
            RecoveryDemo(
                context_key="pick red_cup",
                feature=(0.2 + offset, 0.1, 0.7),
                action_delta=(0.06, -0.03, 0.02, 0.0, 0.0, 0.0, 0.0),
            )
        )

    assert adapter.demo_count("pick red_cup") == 3
    assert adapter.gate_beta("pick red_cup") == 1.0

    pred = adapter.predict_delta("pick red_cup", (0.2, 0.1, 0.7))
    assert pred[0] > 0.04
    assert pred[1] < -0.02
    assert math.sqrt(sum(v * v for v in pred[:6])) <= 0.10 + 1e-6

    # Unrelated context still sees beta = 0 (zero catastrophic forgetting)
    assert adapter.gate_beta("open microwave") == 0.0
    assert adapter.predict_delta("open microwave", (0.2, 0.1, 0.7)) == (0.0,) * 7

    # Chunk application adjusts values cleanly
    base_chunk = ((0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),) * 4
    corrected = adapter.apply_to_chunk("pick red_cup", (0.2, 0.1, 0.7), base_chunk)
    assert len(corrected) == 4
    assert corrected[0][0] > base_chunk[0][0]


def test_runtime_server_distill_and_act_loopback() -> None:
    server = RuntimeInferenceServer(
        host="127.0.0.1",
        port=0,
        backend=StubVLAPolicyBackend(action_horizon=4, base_noise_std=0.01),
    )
    base_url = server.start_background()
    try:
        client = RemoteRuntimeClient(base_url, timeout_s=3.0)
        health0 = client.health()
        assert health0 is not None
        assert health0["residual_demos"] == 0

        req_target = VLAActionRequest(
            instruction="pick red_cup",
            proprioception=(0.3, 0.0, 0.75),
            num_samples=4,
            seed=11,
        )
        before = client.predict_vla_action(req_target)
        assert before.ok is True
        assert "residual_beta" not in before.metadata

        # Push 3 System 2 recovery corrections to POST /v1/vla/distill
        for _ in range(3):
            res = client.distill_recovery(
                RecoveryDistillRequest(
                    context_key="pick red_cup",
                    feature=(0.3, 0.0, 0.75),
                    action_delta=(0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                )
            )
            assert res is not None and res["ok"] is True

        health1 = client.health()
        assert health1 is not None
        assert health1["residual_demos"] == 3

        after = client.predict_vla_action(req_target)
        assert after.ok is True
        assert after.metadata["residual_beta"] == 1.0
        assert after.action_chunk[0][0] > before.action_chunk[0][0] + 0.03

        # Unrelated instruction remains untouched
        other = client.predict_vla_action(
            VLAActionRequest(instruction="place mug", proprioception=(0.3, 0.0, 0.75), seed=11)
        )
        assert other.ok is True
        assert "residual_beta" not in other.metadata
    finally:
        server.stop()


def test_physics_safety_filter_clamps_spikes_and_gripper() -> None:
    shield = PhysicsSafetyFilter(
        max_delta_pos=0.05,
        max_delta_rot=0.20,
        max_accel=0.03,
        smoothing_alpha=1.0,
    )
    # Huge initial velocity & out-of-range gripper get clamped
    a1 = shield.filter_action((0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 2.5))
    assert math.sqrt(a1[0] ** 2 + a1[1] ** 2 + a1[2] ** 2) <= 0.05 + 1e-6
    assert math.sqrt(a1[3] ** 2 + a1[4] ** 2 + a1[5] ** 2) <= 0.20 + 1e-6
    assert a1[6] == 1.0

    # Sudden sign reversal is bounded by max_accel
    a2 = shield.filter_action((-0.05, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5))
    assert abs(a2[0] - a1[0]) <= 0.03 + 1e-6
    assert a2[6] == 0.0


def test_async_chunk_executor_overlaps_rpc_and_reduces_stall() -> None:
    backend = StubVLAPolicyBackend(action_horizon=8)
    rpc_delay_s = 0.030

    def slow_predict(req: VLAActionRequest) -> VLAActionResponse:
        time.sleep(rpc_delay_s)
        return backend.predict(req)

    shield = PhysicsSafetyFilter(max_delta_pos=0.08, max_delta_rot=0.25, max_accel=0.05)
    executor = AsyncChunkExecutor(
        predict_fn=slow_predict,
        safety_filter=shield,
        prefetch_fraction=0.5,
        ensemble_weight=0.5,
    )
    executed: list[tuple[float, ...]] = []
    report = executor.run_rollout(
        total_steps=20,
        build_request=lambda step_i: VLAActionRequest(instruction="pick red_cup", seed=step_i),
        apply_action=lambda act: (executed.append(act), time.sleep(0.010))[0],
    )

    assert report.executed_steps == 20
    assert len(executed) == 20
    assert report.rpc_calls >= 3
    # Because chunks 2+ are prefetched during actuation, total blocking stall is much less
    # than synchronous blocking (rpc_calls * 30ms).
    sync_lower_bound_ms = report.rpc_calls * (rpc_delay_s * 1000.0)
    assert report.total_stall_ms < sync_lower_bound_ms * 0.65
    for act in report.actions:
        assert math.sqrt(act[0] ** 2 + act[1] ** 2 + act[2] ** 2) <= 0.08 + 1e-5
