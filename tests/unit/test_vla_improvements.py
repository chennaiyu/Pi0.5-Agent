from __future__ import annotations

import base64
import io
import math
import random
import time

import numpy as np
from pi05_agent_application.conformal_arbitrator import (
    ArbitrationDecision,
    ConformalArbitrator,
    DecisionCriticalScorer,
    FailureAttribution,
    NonconformitySignal,
    RecoveryAction,
    compute_proprio_residual,
)
from pi05_agent_runtime.async_executor import AsyncChunkExecutor, PhysicsSafetyFilter
from pi05_agent_runtime.client import RemoteRuntimeClient
from pi05_agent_runtime.closed_loop import (
    DualSystemClosedLoopController,
    RecoveryOutcome,
)
from pi05_agent_runtime.protocol import (
    RecoveryDistillRequest,
    ResidualFeedbackRequest,
    VLAActionRequest,
    VLAActionResponse,
)
from pi05_agent_runtime.residual_adapter import RecoveryDemo, ResidualActionAdapter
from pi05_agent_runtime.server import (
    LeRobotVLAPolicyBackend,
    RuntimeInferenceServer,
    StubVLAPolicyBackend,
)
from pi05_agent_runtime.visual_drift import DINOv2VisualEncoder, VisualDriftEstimator
from PIL import Image


def _encode_rgb_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_decision_critical_scorer_and_held_out_calibration() -> None:
    rng = random.Random(7)
    train_nom = [
        NonconformitySignal(
            visual_drift=max(0.0, rng.gauss(0.03, 0.01)),
            action_variance=max(0.0, rng.gauss(0.008, 0.002)),
            residual_3d=max(0.0, rng.gauss(0.10, 0.03)),
            proprio_residual=max(0.0, rng.gauss(0.08, 0.02)),
        )
        for _ in range(60)
    ]
    train_fail = [
        NonconformitySignal(
            visual_drift=max(0.0, rng.gauss(0.04, 0.01)),
            action_variance=max(0.0, rng.gauss(0.06, 0.01)),
            residual_3d=max(0.0, rng.gauss(1.2, 0.2)),
            proprio_residual=max(0.0, rng.gauss(1.5, 0.3)),
        )
        for _ in range(40)
    ]
    cal_nom = [
        NonconformitySignal(
            visual_drift=max(0.0, rng.gauss(0.03, 0.01)),
            action_variance=max(0.0, rng.gauss(0.008, 0.002)),
            residual_3d=max(0.0, rng.gauss(0.10, 0.03)),
            proprio_residual=max(0.0, rng.gauss(0.08, 0.02)),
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
    # All 4 modality weights stay strictly positive and average to 1.0 (sum == 4.0)
    assert len(scorer.weights) == 4
    assert all(w > 0.0 for w in scorer.weights)
    assert abs(sum(scorer.weights) - 4.0) < 1e-2

    # Proprioceptive contact residual detects jammed drawer / grasp slip cleanly
    prop_err = compute_proprio_residual(
        commanded_delta=(0.06, 0.0, 0.0),
        observed_delta=(0.002, 0.0, 0.0),
        gripper_cmd=1.0,
        gripper_obs=0.2,
    )
    assert prop_err > 4.0
    arb.reset_episode()
    dec = None
    for _ in range(4):
        dec = arb.step(
            NonconformitySignal(
                visual_drift=0.03,
                action_variance=0.008,
                residual_3d=0.10,
                proprio_residual=prop_err,
            )
        )
        if dec.should_interrupt:
            break
    assert dec is not None and dec.should_interrupt
    assert dec.attribution is FailureAttribution.CONTACT_OR_PROPRIO_FAULT
    assert dec.recommended_recovery is RecoveryAction.COMPLIANT_RELEASE_AND_REGRASP


def test_episode_calibration_handles_markov_correlation_and_aci_adapts() -> None:
    rng = random.Random(21)

    def _sample_ar1_episode(steps: int = 10, drift_bias: float = 0.0) -> list[NonconformitySignal]:
        ep: list[NonconformitySignal] = []
        v_state = 0.03
        a_state = 0.008
        for _ in range(steps):
            # Strongly autocorrelated AR(1) Markov nominal trajectory (rho = 0.85)
            v_state = max(0.0, 0.85 * v_state + 0.15 * (0.03 + drift_bias) + rng.gauss(0.0, 0.006))
            a_state = max(0.0, 0.85 * a_state + 0.15 * 0.008 + rng.gauss(0.0, 0.0015))
            ep.append(
                NonconformitySignal(
                    visual_drift=v_state,
                    action_variance=a_state,
                    residual_3d=max(0.0, rng.gauss(0.10, 0.03)),
                    proprio_residual=max(0.0, rng.gauss(0.08, 0.02)),
                )
            )
        return ep

    cal_episodes = [_sample_ar1_episode() for _ in range(200)]
    arb_ep = ConformalArbitrator(alpha=0.10, mode="split")
    arb_ep.calibrate_episodes(cal_episodes)
    assert arb_ep.is_episode_calibrated

    # Naive step-level split conformal over-triggers on multi-step episodes, whereas
    # episode-level supremum calibration keeps episode false-alarm rate near/below alpha=0.10.
    arb_naive = ConformalArbitrator(alpha=0.10, mode="split")
    arb_naive.calibrate([sig for ep in cal_episodes for sig in ep])

    ep_false_alarms = 0
    naive_false_alarms = 0
    for _ in range(200):
        ep = _sample_ar1_episode()
        if any(arb_ep.step(sig).should_interrupt for sig in ep):
            ep_false_alarms += 1
        if any(arb_naive.step(sig).should_interrupt for sig in ep):
            naive_false_alarms += 1
    assert ep_false_alarms / 200.0 <= 0.14
    assert ep_false_alarms < naive_false_alarms

    # Adaptive Conformal Inference (ACI) lowers effective_alpha under benign gradual shift
    arb_aci = ConformalArbitrator(alpha=0.10, mode="aci", aci_gamma=0.08)
    arb_aci.calibrate([sig for ep in cal_episodes[:20] for sig in ep])
    initial_alpha = arb_aci.effective_alpha
    # Feed persistent benign shift so ACI adapts threshold upward (effective_alpha decreases)
    for _ in range(15):
        arb_aci.step(
            NonconformitySignal(
                visual_drift=0.25, action_variance=0.008, residual_3d=0.10, proprio_residual=0.08
            )
        )
    assert arb_aci.effective_alpha < initial_alpha


def test_residual_adapter_semantic_gating_and_safe_rollback() -> None:
    adapter = ResidualActionAdapter(
        action_dim=7, max_delta_norm=0.10, ramp_samples=3, similarity_threshold=0.55
    )

    # Zero degradation on unseen context
    assert adapter.gate_beta("pick red_cup") == 0.0
    assert adapter.predict_delta("pick red_cup", (0.2, 0.1, 0.7)) == (0.0,) * 7

    for offset in (0.0, 0.01, -0.01):
        adapter.record_recovery(
            RecoveryDemo(
                context_key="pick red cup",
                feature=(0.2 + offset, 0.1, 0.7),
                action_delta=(0.06, -0.03, 0.02, 0.0, 0.0, 0.0, 0.0),
            )
        )

    assert adapter.gate_beta("pick red cup") == 1.0
    # Paraphrased instruction ("pick the red cup") generalizes smoothly via semantic similarity!
    paraphrase_beta = adapter.gate_beta("pick the red cup")
    assert paraphrase_beta > 0.7
    pred_para = adapter.predict_delta("pick the red cup", (0.2, 0.1, 0.7))
    assert pred_para[0] > 0.03
    assert math.sqrt(sum(v * v for v in pred_para[:6])) <= 0.10 + 1e-6

    # Unrelated context stays strictly beta = 0.0 (zero catastrophic forgetting)
    assert adapter.gate_beta("open microwave door") == 0.0
    assert adapter.predict_delta("open microwave door", (0.2, 0.1, 0.7)) == (0.0,) * 7

    # Safe Conformal Rollback: harmful outcomes rapidly damp trust to 0.0
    t1 = adapter.record_outcome("pick red cup", improved=False)
    t2 = adapter.record_outcome("pick red cup", improved=False)
    assert t1 < 1.0
    assert t2 == 0.0
    assert adapter.gate_beta("pick red cup") == 0.0
    assert adapter.predict_delta("pick red cup", (0.2, 0.1, 0.7)) == (0.0,) * 7


def test_visual_drift_estimator_and_server_image_drift_plus_feedback() -> None:
    est = VisualDriftEstimator()
    img_nom = np.full((32, 32, 3), 120, dtype=np.uint8)
    img_nom[8:24, 8:24] = [220, 40, 40]
    img_shifted = np.full((32, 32, 3), 30, dtype=np.uint8)
    img_shifted[0:16, 16:32] = [40, 220, 40]

    assert est.compute_drift(img_nom) == 0.0
    assert est.compute_drift(img_nom) == 0.0
    drift_shifted = est.compute_drift(img_shifted)
    assert drift_shifted > 0.05

    server = RuntimeInferenceServer(
        host="127.0.0.1",
        port=0,
        backend=StubVLAPolicyBackend(action_horizon=4, base_noise_std=0.01),
    )
    base_url = server.start_background()
    try:
        client = RemoteRuntimeClient(base_url, timeout_s=3.0)
        b64_nom = _encode_rgb_b64(img_nom)
        b64_shift = _encode_rgb_b64(img_shifted)

        r1 = client.predict_vla_action(
            VLAActionRequest(instruction="pick red cup", image_b64=b64_nom, seed=11)
        )
        r2 = client.predict_vla_action(
            VLAActionRequest(instruction="pick red cup", image_b64=b64_shift, seed=11)
        )
        assert r1.ok and r2.ok
        assert r1.metadata.get("visual_drift_source") == "visual_encoder"
        assert r1.visual_drift == 0.0
        assert r2.visual_drift > 0.05

        # Distill -> verify residual active -> rollback via /v1/vla/feedback
        for _ in range(3):
            res = client.distill_recovery(
                RecoveryDistillRequest(
                    context_key="pick red cup",
                    feature=(0.3, 0.0, 0.75),
                    action_delta=(0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                )
            )
            assert res is not None and res["ok"] is True

        # Paraphrased query activates residual adapter!
        r_para = client.predict_vla_action(
            VLAActionRequest(instruction="pick the red cup", proprioception=(0.3, 0.0, 0.75), seed=11)
        )
        assert r_para.ok and float(r_para.metadata.get("residual_beta", 0.0)) > 0.7

        # Negative conformal feedback rolls back trust over HTTP
        client.report_residual_feedback(
            ResidualFeedbackRequest(context_key="pick red cup", improved=False)
        )
        fb2 = client.report_residual_feedback(
            ResidualFeedbackRequest(context_key="pick red cup", improved=False)
        )
        assert fb2 is not None and fb2["trust"] == 0.0
        assert fb2["gate_beta"] == 0.0
    finally:
        server.stop()


def test_end_to_end_dual_system_closed_loop_interrupt_recover_distill_and_rollback() -> None:
    server = RuntimeInferenceServer(
        host="127.0.0.1",
        port=0,
        backend=StubVLAPolicyBackend(action_horizon=6, base_noise_std=0.01),
    )
    base_url = server.start_background()
    try:
        client = RemoteRuntimeClient(base_url, timeout_s=3.0)
        rng = random.Random(9)
        cal = [
            NonconformitySignal(
                visual_drift=max(0.0, rng.gauss(0.02, 0.005)),
                action_variance=max(0.0, rng.gauss(0.005, 0.002)),
                residual_3d=max(0.0, rng.gauss(0.08, 0.02)),
                proprio_residual=max(0.0, rng.gauss(0.05, 0.02)),
            )
            for _ in range(80)
        ]
        arb = ConformalArbitrator(alpha=0.10, mode="martingale")
        arb.calibrate(cal)

        controller = DualSystemClosedLoopController(
            client=client,
            arbitrator=arb,
            safety_filter=PhysicsSafetyFilter(),
            max_recoveries=2,
        )

        # Episode 1: contact jam occurs at step 2; System 2 recovers & auto-distills delta
        recovered_state = {"fixed": False}

        def measure_sig(
            step_i: int, _act: tuple[float, ...], resp: VLAActionResponse
        ) -> NonconformitySignal:
            if not recovered_state["fixed"] and step_i >= 2:
                return NonconformitySignal(
                    visual_drift=resp.visual_drift,
                    action_variance=resp.action_variance,
                    residual_3d=0.08,
                    proprio_residual=3.5,
                )
            return NonconformitySignal(
                visual_drift=resp.visual_drift,
                action_variance=resp.action_variance,
                residual_3d=0.08,
                proprio_residual=0.05,
            )

        def handle_recovery(dec: ArbitrationDecision, _step: int) -> RecoveryOutcome:
            assert dec.attribution is FailureAttribution.CONTACT_OR_PROPRIO_FAULT
            assert dec.recommended_recovery is RecoveryAction.COMPLIANT_RELEASE_AND_REGRASP
            recovered_state["fixed"] = True
            return RecoveryOutcome(
                recovered=True,
                feature=(0.3, 0.0, 0.75),
                correction_delta=(0.04, 0.0, 0.02, 0.0, 0.0, 0.0, 0.0),
                detail="released jam and re-aligned gripper",
            )

        ep1 = controller.execute_subgoal(
            instruction="pull kitchen drawer",
            total_steps=8,
            build_request=lambda i: VLAActionRequest(
                instruction="pull kitchen drawer", proprioception=(0.3, 0.0, 0.75), seed=i
            ),
            apply_action=lambda _act: None,
            measure_signal=measure_sig,
            on_recovery=handle_recovery,
        )
        assert ep1.success is True
        assert ep1.interruptions == 1
        assert ep1.recoveries_succeeded == 1
        assert ep1.distilled_count == 1
        assert ep1.last_attribution is FailureAttribution.CONTACT_OR_PROPRIO_FAULT
        assert server.residual_adapter.demo_count("pull kitchen drawer") == 1

        # Episode 2: active residual still fails -> automatic Safe Conformal Rollback triggers!
        ep2 = controller.execute_subgoal(
            instruction="pull kitchen drawer",
            total_steps=6,
            build_request=lambda i: VLAActionRequest(
                instruction="pull kitchen drawer", proprioception=(0.3, 0.0, 0.75), seed=i
            ),
            apply_action=lambda _act: None,
            measure_signal=lambda _i, _a, _r: NonconformitySignal(
                visual_drift=0.02, action_variance=0.005, residual_3d=0.08, proprio_residual=4.0
            ),
            on_recovery=None,
        )
        assert ep2.success is False
        assert ep2.rolled_back is True
        assert server.residual_adapter.context_trust("pull kitchen drawer") < 1.0
    finally:
        server.stop()


def test_physics_safety_filter_clamps_spikes_and_gripper() -> None:
    shield = PhysicsSafetyFilter(
        max_delta_pos=0.05,
        max_delta_rot=0.20,
        max_accel=0.03,
        smoothing_alpha=1.0,
    )
    a1 = shield.filter_action((0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 2.5))
    assert math.sqrt(a1[0] ** 2 + a1[1] ** 2 + a1[2] ** 2) <= 0.05 + 1e-6
    assert math.sqrt(a1[3] ** 2 + a1[4] ** 2 + a1[5] ** 2) <= 0.20 + 1e-6
    assert a1[6] == 1.0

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
    sync_lower_bound_ms = report.rpc_calls * (rpc_delay_s * 1000.0)
    assert report.total_stall_ms < sync_lower_bound_ms * 0.65
    for act in report.actions:
        assert math.sqrt(act[0] ** 2 + act[1] ** 2 + act[2] ** 2) <= 0.08 + 1e-5


def test_lerobot_backend_dynamic_keys_and_multi_sample_variance() -> None:
    class _Feat:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

    class _Cfg:
        def __init__(self) -> None:
            self.n_action_steps = 6
            self.input_features = {
                "observation.images.front": _Feat((3, 64, 64)),
                "observation.images.wrist": _Feat((3, 64, 64)),
                "observation.state": _Feat((8,)),
            }

    class _FakeSmolVLAPolicy:
        config = _Cfg()

        def __init__(self) -> None:
            self.calls = 0
            self.seen_keys: list[set[str]] = []

        def predict_action_chunk(self, batch: dict[str, object]) -> np.ndarray:
            self.calls += 1
            self.seen_keys.append(set(batch.keys()))
            state = batch["observation.state"]
            assert isinstance(state, np.ndarray) and state.shape == (1, 8)
            assert batch["task"] == ["pick up the black bowl"]
            # Simulate stochastic flow-matching dispersion across samples
            base = np.full((1, 6, 7), 0.02 * self.calls, dtype=np.float32)
            base[:, :, 6] = 1.0
            return base

    fake_policy = _FakeSmolVLAPolicy()
    backend = LeRobotVLAPolicyBackend(
        model_id="lerobot/smolvla_base",
        device="cpu",
        action_horizon=6,
        action_dim=7,
        image_size=64,
        policy_override=fake_policy,
    )
    img = np.full((32, 32, 3), 100, dtype=np.uint8)
    resp = backend.predict(
        VLAActionRequest(
            instruction="pick up the black bowl",
            image_b64=_encode_rgb_b64(img),
            proprioception=(0.1, 0.2, 0.7),
            num_samples=4,
            seed=99,
        )
    )
    assert resp.ok is True
    assert fake_policy.calls == 4
    assert {
        "observation.images.front",
        "observation.images.wrist",
        "observation.state",
        "task",
    }.issubset(fake_policy.seen_keys[0])
    assert len(resp.action_chunk) == 6
    assert len(resp.action_chunk[0]) == 7
    assert resp.action_variance > 0.0001
    assert resp.metadata["num_samples"] == 4


def test_dinov2_encoder_falls_back_gracefully_without_gpu_deps() -> None:
    enc = DINOv2VisualEncoder(model_id="nonexistent/local-dummy-dinov2", device="cpu")
    img = np.full((32, 32, 3), 90, dtype=np.uint8)
    vec = enc.encode(img)
    assert vec.ndim == 1 and vec.size > 0
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-6


def test_max_normalized_conformal_prevents_high_variance_modality_drowning() -> None:
    rng = random.Random(33)
    # Nominal calibration episodes where action_variance occasionally spikes high (0.09)
    # while proprio_residual stays tightly bounded (~0.10).
    cal_eps: list[list[NonconformitySignal]] = []
    for _ in range(40):
        ep = [
            NonconformitySignal(
                visual_drift=max(0.0, rng.gauss(0.02, 0.005)),
                action_variance=0.09 if step_i == 4 else max(0.0, rng.gauss(0.005, 0.002)),
                residual_3d=0.05,
                proprio_residual=max(0.0, rng.gauss(0.10, 0.03)),
            )
            for step_i in range(8)
        ]
        cal_eps.append(ep)

    arb_sum = ConformalArbitrator(alpha=0.10, mode="split", aggregation="sum")
    arb_sum.calibrate_episodes(cal_eps)
    arb_max = ConformalArbitrator(alpha=0.10, mode="split", aggregation="max_normalized")
    arb_max.calibrate_episodes(cal_eps)

    # Pure contact jam: visual=0.02, action_var=0.005, proprio_residual=0.85 (moderate vs action spike)
    jam_sig = NonconformitySignal(
        visual_drift=0.02, action_variance=0.005, residual_3d=0.05, proprio_residual=0.85
    )
    dec_max = arb_max.step(jam_sig)
    assert dec_max.should_interrupt is True
    assert dec_max.attribution is FailureAttribution.CONTACT_OR_PROPRIO_FAULT
    # Meanwhile sum-mode threshold is inflated by action_variance spike
    assert arb_sum.quantile_threshold > arb_max.quantile_threshold


def test_few_shot_residual_adapter_is_spatially_invariant() -> None:
    adapter = ResidualActionAdapter(action_dim=7, max_delta_norm=0.5, ramp_samples=1)
    adapter.record_recovery(
        RecoveryDemo(
            context_key="pick bowl",
            feature=(-0.10, 0.05, 0.80),
            action_delta=(0.35, -0.30, 0.0, 0.0, 0.0, 0.0, 0.0),
        )
    )
    # Query at a very different workspace pose: few-shot constant bias must NOT flip sign!
    pred_far = adapter.predict_delta("pick bowl", (0.25, -0.20, 0.65))
    assert pred_far[0] > 0.30
    assert pred_far[1] < -0.25


def test_persistence_aligned_conformal_ignores_single_frame_spike_and_catches_sustained_fault() -> (
    None
):
    rng = random.Random(77)
    # Nominal rollouts each contain a single 1-frame transient grasp contact spike (proprio=2.8),
    # while sustained nominal proprio stays ~0.35.
    cal_eps: list[list[NonconformitySignal]] = []
    for _ in range(30):
        ep = [
            NonconformitySignal(
                visual_drift=max(0.0, rng.gauss(0.01, 0.003)),
                action_variance=max(0.0, rng.gauss(0.002, 0.0005)),
                residual_3d=0.0,
                proprio_residual=2.8 if step_i == 5 else max(0.0, rng.gauss(0.35, 0.08)),
            )
            for step_i in range(12)
        ]
        cal_eps.append(ep)

    arb = ConformalArbitrator(
        alpha=0.10, mode="split", aggregation="max_normalized", min_consecutive=3
    )
    arb.calibrate_episodes(cal_eps)

    # A 1-frame spike must NOT trigger false alarm
    arb.reset_episode()
    assert not arb.step(
        NonconformitySignal(visual_drift=0.01, action_variance=0.002, proprio_residual=2.8)
    ).should_interrupt
    assert not arb.step(
        NonconformitySignal(visual_drift=0.01, action_variance=0.002, proprio_residual=0.35)
    ).should_interrupt

    # Sustained moderate fault (1.6 for 3 consecutive steps) MUST trigger!
    arb.reset_episode()
    fault = NonconformitySignal(visual_drift=0.01, action_variance=0.002, proprio_residual=1.6)
    d1 = arb.step(fault)
    d2 = arb.step(fault)
    d3 = arb.step(fault)
    assert not d1.should_interrupt and not d2.should_interrupt
    assert d3.should_interrupt is True
    assert d3.attribution is FailureAttribution.CONTACT_OR_PROPRIO_FAULT


def test_bonferroni_conformal_isolates_heavy_tail_modality_and_preserves_attribution() -> None:
    rng = random.Random(99)
    cal_eps: list[list[NonconformitySignal]] = []
    for ep_i in range(25):
        ep = [
            NonconformitySignal(
                visual_drift=max(0.0, rng.gauss(0.002, 0.0005)),
                # Heavy-tailed spike in action_variance on 1 episode must NOT inflate proprio bound
                action_variance=0.04 if (ep_i == 0 and step_i in (3, 4, 5)) else 0.0002,
                residual_3d=0.0,
                proprio_residual=max(0.0, rng.gauss(0.45, 0.12)),
            )
            for step_i in range(10)
        ]
        cal_eps.append(ep)

    arb = ConformalArbitrator(alpha=0.10, mode="split", aggregation="bonferroni", min_consecutive=3)
    q_hat = arb.calibrate_episodes(cal_eps)
    assert q_hat == 1.0

    # 1. Sustained proprio fault triggers cleanly despite action_variance outlier in cal set
    arb.reset_episode()
    jam = NonconformitySignal(visual_drift=0.002, action_variance=0.0003, proprio_residual=2.2)
    decs = [arb.step(jam) for _ in range(3)]
    assert decs[-1].should_interrupt is True
    assert decs[-1].attribution is FailureAttribution.CONTACT_OR_PROPRIO_FAULT

    # 2. Visual shift with minor action_variance jitter MUST attribute to PERCEPTION_SHIFT
    arb.reset_episode()
    vis = NonconformitySignal(visual_drift=0.45, action_variance=0.003, proprio_residual=0.5)
    v_decs = [arb.step(vis) for _ in range(3)]
    assert v_decs[-1].should_interrupt is True
    assert v_decs[-1].attribution is FailureAttribution.PERCEPTION_SHIFT
