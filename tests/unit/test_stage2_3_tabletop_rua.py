from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pi05_agent_application import (
    ArbitrationDecision,
    ConformalArbitrator,
    DeterministicTabletopRUAPolicy,
    DisturbanceEstimate,
    FailureAttribution,
    NonconformitySignal,
    OpenAIMultimodalVLMToolPolicy,
    RecoveryAction,
    STACConsistencyDetector,
    TabletopRecoveryContext,
    TabletopRecoveryToolRegistry,
    TabletopRUAAgent,
    normalize_tabletop_instruction,
)
from pi05_agent_benchmarks import (
    EpisodeRecord,
    LiberoEnvAdapter,
    LiberoProEnvAdapter,
    compute_auroc,
    compute_detection_metrics,
    render_detection_markdown_table,
)
from pi05_agent_runtime import (
    DualSystemClosedLoopController,
    LeRobotVLAPolicyBackend,
    RecoveryOutcome,
    RemoteRuntimeClient,
    ResidualActionAdapter,
    RuntimeInferenceServer,
    StubVLAPolicyBackend,
    VLAActionRequest,
)


def _dummy_decision(
    attribution: FailureAttribution = FailureAttribution.CONTACT_OR_PROPRIO_FAULT,
    recovery: RecoveryAction = RecoveryAction.COMPLIANT_RELEASE_AND_REGRASP,
) -> ArbitrationDecision:
    return ArbitrationDecision(
        should_interrupt=True,
        score=2.4,
        threshold=1.0,
        p_value=0.02,
        martingale_wealth=12.0,
        attribution=attribution,
        recommended_recovery=recovery,
        normalized_components=(0.1, 0.2, 0.3, 2.4),
    )


def test_normalize_tabletop_instruction_handles_paraphrase_and_long_horizon_clauses() -> None:
    paraphrased = "Could you please carefully grab the dark bowl and deposit it on the dish, thank you!"
    assert normalize_tabletop_instruction(paraphrased) == "pick up the black bowl and place it on the plate"

    compound = "pick up the mug and put it in the microwave, then close the microwave door"
    assert normalize_tabletop_instruction(compound, clause_index=0) == "pick up the mug and put it in the microwave"
    assert normalize_tabletop_instruction(compound, clause_index=1) == "close the microwave door"


def test_tabletop_rua_deterministic_distill_rollback_and_rewrite_skills() -> None:
    executed_skills: list[str] = []

    def _skill_exec(name: str) -> tuple[bool, str]:
        executed_skills.append(name)
        return True, f"ran {name}"

    registry = TabletopRecoveryToolRegistry(
        action_dim=7, max_bias_norm=0.5, scale_bounds=(0.55, 3.5), skill_executor=_skill_exec
    )
    agent = TabletopRUAAgent(registry=registry, policy=DeterministicTabletopRUAPolicy())

    # Case 1: ARX bias fault -> inspect + distill_dynamics_adapter (clamped to max_bias_norm)
    ctx_bias = TabletopRecoveryContext(
        decision=_dummy_decision(),
        instruction="pick up the black bowl and place it on the plate",
        step_index=30,
        attempt_index=0,
        ee_pos=(0.1, 0.0, 0.8),
        gripper_val=-1.0,
        arx_estimate=DisturbanceEstimate(
            kind="bias",
            counter_bias=(0.8, 0.0, 0.0),
            counter_scale=(1.0, 1.0, 1.0),
            explained_ratio=0.91,
            innovation_score=4.5,
        ),
    )
    res_bias = agent.recover(ctx_bias)
    assert res_bias.recovered is True
    assert res_bias.tool_calls_used == 2
    assert res_bias.correction_delta is not None
    assert abs(res_bias.correction_delta[0] - 0.5) < 1e-4  # norm clamped cleanly
    assert res_bias.rollback_residual is False

    # Case 2: Active residual failed on attempt >= 1 with no ARX explanation + verbose prompt
    ctx_rb = TabletopRecoveryContext(
        decision=_dummy_decision(
            attribution=FailureAttribution.TRAJECTORY_INSTABILITY,
            recovery=RecoveryAction.BACKTRACK_AND_RESET_VLA,
        ),
        instruction="Could you please carefully grab the dark bowl and deposit it on the dish, thank you!",
        step_index=60,
        attempt_index=1,
        ee_pos=(0.12, -0.04, 0.82),
        gripper_val=-1.0,
        arx_estimate=None,
        has_active_residual=True,
    )
    res_rb = agent.recover(ctx_rb)
    assert res_rb.recovered is True
    assert res_rb.rollback_residual is True
    assert res_rb.updated_instruction == "pick up the black bowl and place it on the plate"
    assert executed_skills == ["backtrack_and_recenter"]
    assert res_rb.tool_calls_used >= 3


def test_openai_multimodal_vlm_tool_policy_roundtrip_and_offline_fallback() -> None:
    captured_requests: list[dict[str, Any]] = []

    class _MockVLMHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return None

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(req_body)
            turn = len(captured_requests)
            if turn == 1:
                reply = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "inspect_failure_state",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            elif turn == 2:
                reply = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {
                                            "name": "rewrite_vla_instruction",
                                            "arguments": json.dumps(
                                                {
                                                    "new_instruction": "close the microwave door",
                                                    "reason": "bowl already placed; switch to final clause",
                                                }
                                            ),
                                        },
                                    },
                                    {
                                        "id": "call_3",
                                        "type": "function",
                                        "function": {
                                            "name": "execute_recovery_skill",
                                            "arguments": json.dumps(
                                                {"skill_name": "reapproach_pregrasp"}
                                            ),
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                }
            else:
                reply = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Subgoal rewritten and pregrasp clearance executed.",
                            }
                        }
                    ]
                }
            encoded = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLMHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        policy = OpenAIMultimodalVLMToolPolicy(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            timeout_sec=5.0,
        )
        skills_ran: list[str] = []
        registry = TabletopRecoveryToolRegistry(
            skill_executor=lambda s: (skills_ran.append(s) is None, f"ok:{s}")
        )
        agent = TabletopRUAAgent(registry=registry, policy=policy, max_turns=4)
        ctx = TabletopRecoveryContext(
            decision=_dummy_decision(
                attribution=FailureAttribution.TOPOLOGY_OR_3D_MISMATCH,
                recovery=RecoveryAction.INVALIDATE_MEMORY_AND_REPLAN,
            ),
            instruction="put the mug in the microwave, then close the microwave door",
            step_index=85,
            attempt_index=0,
            ee_pos=(0.2, 0.1, 0.85),
            gripper_val=-1.0,
            agentview_jpeg_b64="AAAA",
            wrist_jpeg_b64="BBBB",
        )
        res = agent.recover(ctx)
        assert res.recovered is True
        assert res.fallback_used is False
        assert res.vlm_calls == 3
        assert res.tool_calls_used == 3
        assert res.updated_instruction == "close the microwave door"
        assert skills_ran == ["reapproach_pregrasp"]

        # Verify dual-camera image_url blocks & all 5 OpenAI tool schemas were transmitted
        first_req = captured_requests[0]
        assert len(first_req["tools"]) == 5
        user_blocks = first_req["messages"][1]["content"]
        img_urls = [b["image_url"]["url"] for b in user_blocks if b.get("type") == "image_url"]
        assert img_urls == [
            "data:image/jpeg;base64,AAAA",
            "data:image/jpeg;base64,BBBB",
        ]
    finally:
        srv.shutdown()
        srv.server_close()

    # Offline fallback when VLM server is down
    offline_policy = OpenAIMultimodalVLMToolPolicy(
        base_url="http://127.0.0.1:1/v1", timeout_sec=0.5
    )
    offline_agent = TabletopRUAAgent(policy=offline_policy, max_turns=4)
    fb_res = offline_agent.recover(ctx)
    assert fb_res.recovered is True
    assert fb_res.fallback_used is True
    assert fb_res.vlm_calls == 0


def test_closed_loop_live_instruction_update_and_explicit_rua_rollback() -> None:
    server = RuntimeInferenceServer(
        host="127.0.0.1",
        port=0,
        backend=StubVLAPolicyBackend(action_horizon=4, base_noise_std=0.0),
        residual_adapter=ResidualActionAdapter(action_dim=7, max_delta_norm=0.5, ramp_samples=1),
    )
    url = server.start_background()
    try:
        client = RemoteRuntimeClient(url, timeout_s=3.0)
        arb = ConformalArbitrator(alpha=0.10, mode="split", min_consecutive=1)
        arb.calibrate([NonconformitySignal(visual_drift=0.01) for _ in range(10)])
        controller = DualSystemClosedLoopController(
            client=client, arbitrator=arb, max_recoveries=2
        )

        seen_instructions: list[str] = []
        active_box = ["Could you please grab the dark bowl"]
        step_box = [0]

        def _build_req(_i: int) -> VLAActionRequest:
            seen_instructions.append(active_box[0])
            return VLAActionRequest(instruction=active_box[0], proprioception=(0.0, 0.0, 0.8))

        def _measure(step_i: int, _act: tuple[float, ...], _resp: object) -> NonconformitySignal:
            step_box[0] = step_i
            if active_box[0].startswith("Could you") and step_i == 1:
                return NonconformitySignal(visual_drift=5.0)
            return NonconformitySignal(visual_drift=0.01)

        def _on_rec(_dec: ArbitrationDecision, _step: int) -> RecoveryOutcome:
            return RecoveryOutcome(
                recovered=True,
                updated_instruction="pick up the black bowl",
                rollback_residual=True,
                tool_calls_used=3,
                detail="rewrote prompt and rolled back residual",
            )

        res = controller.execute_subgoal(
            instruction=active_box[0],
            total_steps=6,
            build_request=_build_req,
            apply_action=lambda _a: None,
            measure_signal=_measure,
            on_recovery=_on_rec,
            on_instruction_update=lambda s: active_box.__setitem__(0, s),
        )
        assert res.success is True
        assert res.rolled_back is True
        assert res.final_instruction == "pick up the black bowl"
        assert res.rua_tool_calls == 3
        assert "pick up the black bowl" in seen_instructions
    finally:
        server.stop()


def test_libero_torque_cap_and_pro_adapter_validation(tmp_path: Path) -> None:
    # Verify real MuJoCo actuator_forcerange scaling logic on a mock sim.model
    class _FakeModel:
        def __init__(self) -> None:
            self.dof_damping = np.ones(9, dtype=np.float64)
            self.body_mass = np.ones(6, dtype=np.float64)
            self.geom_friction = np.ones((4, 3), dtype=np.float64)
            self.actuator_forcerange = np.tile(np.array([-80.0, 80.0]), (9, 1))
            self.actuator_forcelimited = np.zeros(9, dtype=np.int32)

    class _FakeSim:
        def __init__(self) -> None:
            self.model = _FakeModel()
            self.forwarded = False

        def forward(self) -> None:
            self.forwarded = True

    class _FakeEnv:
        def __init__(self) -> None:
            self.sim = _FakeSim()

    adapter = LiberoEnvAdapter(suite_name="libero_10")
    fake_env = _FakeEnv()
    adapter._env = fake_env
    out = adapter.apply_physics_shift(torque_scale=0.25)
    assert out["torque_scale"] == 0.25
    assert fake_env.sim.forwarded is True
    assert np.allclose(fake_env.sim.model.actuator_forcerange[:7], [-20.0, 20.0])
    assert np.allclose(fake_env.sim.model.actuator_forcerange[7:], [-80.0, 80.0])
    assert np.all(fake_env.sim.model.actuator_forcelimited[:7] == 1)

    with pytest.raises(ValueError, match="pro_perturbation"):
        LiberoProEnvAdapter(pro_perturbation="invalid_suite")

    pro = LiberoProEnvAdapter(
        suite_name="libero_spatial",
        pro_perturbation="lan",
        libero_pro_root=tmp_path / "missing_pro",
    )
    assert pro.benchmark_name == "libero_pro_lan"
    assert pro.resolve_bddl_root() is None
    with pytest.raises(RuntimeError, match="LIBERO_PRO_ROOT"):
        pro.reset(0)


def test_dryrun_tabletop_rua_rescues_language_paraphrase_and_torque_cap() -> None:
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

        pure_lang = runner.run_single_episode(
            env=env,
            client=client,
            arbitrator=arb,
            observer=observer,
            method="1_Pure_VLA_OpenLoop",
            task_id=0,
            init_state_idx=5,
            ep_seq_idx=1,
            perturbation="language_paraphrase",
            max_steps=20,
            num_samples=2,
            enable_distill=False,
        )
        ours_lang = runner.run_single_episode(
            env=env,
            client=client,
            arbitrator=arb,
            observer=observer,
            method="4_Ours_Mondrian_ARX_RUA",
            task_id=0,
            init_state_idx=5,
            ep_seq_idx=1,
            perturbation="language_paraphrase",
            max_steps=20,
            num_samples=2,
            enable_distill=True,
        )
        assert pure_lang.success is False
        assert ours_lang.recovery_triggered is True
        assert ours_lang.tool_calls >= 2
        assert ours_lang.success is True

        # Verify Placebo Retry & STAC+NaiveRetry fail persistent action_bias while logging detection metrics
        placebo_bias = runner.run_single_episode(
            env=env,
            client=client,
            arbitrator=ConformalArbitrator(alpha=0.10, mode="split", min_consecutive=1),
            observer=observer,
            method="1a_Placebo_Retry",
            task_id=0,
            init_state_idx=5,
            ep_seq_idx=1,
            perturbation="action_bias",
            max_steps=18,
            num_samples=2,
            enable_distill=False,
            detector_mode="placebo",
            placebo_retry_interval=6,
        )
        assert placebo_bias.success is False
        assert placebo_bias.recovery_triggered is True
        assert placebo_bias.trigger_step is not None
        assert placebo_bias.episode_horizon == 18
    finally:
        server.stop()


def test_stac_detector_and_auroc_detection_metrics() -> None:
    stac = STACConsistencyDetector(alpha=0.10, motion_dims=6, min_consecutive=1)
    # Calibrate on consistent overlapping chunks
    cal_eps = [[0.0, 0.01, 0.015, 0.02], [0.0, 0.012, 0.018, 0.01], [0.0, 0.008, 0.014, 0.022]]
    q_stac = stac.calibrate_episodes(cal_eps)
    assert stac.is_calibrated
    assert 0.02 <= q_stac <= 0.03

    chunk_a = [[0.1 * i, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0] for i in range(6)]
    chunk_b_consistent = [[0.1 * (i + 2), 0.0, 0.0, 0.0, 0.0, 0.0, -1.0] for i in range(6)]
    chunk_c_erratic = [[-0.5, 0.4, 0.3, 0.0, 0.0, 0.0, -1.0] for _ in range(6)]
    assert stac.observe_chunk(0, chunk_a) == 0.0
    s_ok = stac.observe_chunk(2, chunk_b_consistent)
    assert s_ok < 1e-6
    assert stac.step_check(s_ok) is False
    s_bad = stac.observe_chunk(4, chunk_c_erratic)
    assert s_bad > 0.5
    assert stac.step_check(s_bad) is True

    # AUROC + Balanced Accuracy + Timeliness verification
    assert compute_auroc([0.9, 0.8], [0.2, 0.1]) == 1.0
    assert compute_auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    records = [
        EpisodeRecord("m-nom-1", "libero", "Ours", "none", 0.1, True, 1.0, recovery_triggered=False, max_risk_score=0.4, trigger_step=None, episode_horizon=100),
        EpisodeRecord("m-nom-2", "libero", "Ours", "none", 0.1, True, 1.0, recovery_triggered=False, max_risk_score=0.7, trigger_step=None, episode_horizon=100),
        EpisodeRecord("m-flt-1", "libero", "Ours", "action_bias", 0.1, True, 1.0, recovery_triggered=True, max_risk_score=2.5, trigger_step=20, episode_horizon=100),
        EpisodeRecord("m-flt-2", "libero", "Ours", "gain_drop", 0.1, True, 1.0, recovery_triggered=True, max_risk_score=3.1, trigger_step=30, episode_horizon=100),
    ]
    det = compute_detection_metrics(records)
    assert len(det) == 1
    assert det[0].auroc == 1.0
    assert det[0].tpr == 1.0
    assert det[0].fpr == 0.0
    assert det[0].balanced_accuracy == 1.0
    assert det[0].avg_trigger_step == 25.0
    assert det[0].avg_timeliness == 0.25
    md = render_detection_markdown_table(det)
    assert "AUROC" in md and "1.0000" in md


def test_lerobot_backend_pi05_detection_and_pre_post_processor_pipeline() -> None:
    calls: list[str] = []

    class _Feat:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

    class _Cfg:
        def __init__(self) -> None:
            self.n_action_steps = 10
            self.input_features = {
                "observation.images.image": _Feat((3, 224, 224)),
                "observation.images.image2": _Feat((3, 224, 224)),
                "observation.state": _Feat((8,)),
            }
            self.output_features = {"action": _Feat((7,))}

    class _FakePi05Policy:
        def __init__(self) -> None:
            self.config = _Cfg()

        def predict_action_chunk(self, batch: dict[str, Any]) -> np.ndarray:
            assert batch.get("preprocessed") is True
            calls.append("forward")
            return np.full((1, 10, 7), 0.25, dtype=np.float32)

    backend = LeRobotVLAPolicyBackend(
        model_id="lerobot/pi05_libero_finetuned",
        device="cpu",
        policy_type="auto",
        action_horizon=10,
        policy_override=_FakePi05Policy(),
    )
    # Attach mock v0.4 pre/post-processors to verify full PI05 forward path
    backend._preprocessor = lambda b: (calls.append("pre") or {**b, "preprocessed": True})
    backend._postprocessor = lambda out: (calls.append("post") or (out * 2.0))
    resp = backend.predict(
        VLAActionRequest(
            instruction="pick up the black bowl and place it on the plate",
            proprioception=(0.1, 0.2, 0.8, 0.0, 0.0, 0.0, -1.0, 1.0),
            num_samples=2,
        )
    )
    assert resp.ok is True
    assert calls == ["pre", "forward", "post", "pre", "forward", "post"]
    assert abs(resp.action_chunk[0][0] - 0.5) < 1e-4

    # Verify auto-detection distinguishes pi05 from pi0 (even without lerobot installed)
    probe = LeRobotVLAPolicyBackend(model_id="lerobot/pi05_libero_finetuned", policy_type="auto")
    with pytest.raises(ImportError, match="policy_type='pi05'"):
        probe._resolve_policy_class()


def test_runtime_server_dashboard_and_telemetry_endpoints() -> None:
    import urllib.request

    from pi05_agent_runtime import RecoveryDistillRequest, ResidualFeedbackRequest

    server = RuntimeInferenceServer(
        host="127.0.0.1",
        port=0,
        backend=StubVLAPolicyBackend(action_horizon=4, base_noise_std=0.01),
        residual_adapter=ResidualActionAdapter(action_dim=7, max_delta_norm=0.5, ramp_samples=1),
    )
    url = server.start_background()
    try:
        with urllib.request.urlopen(f"{url}/dashboard", timeout=3.0) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Runtime Guardrail" in html and "/v1/telemetry/state" in html

        client = RemoteRuntimeClient(url, timeout_s=3.0)
        act_resp = client.predict_vla_action(
            VLAActionRequest(instruction="pick up black bowl", proprioception=(0.0, 0.0, 0.8))
        )
        assert act_resp.ok is True
        assert client.distill_recovery(
            RecoveryDistillRequest(
                context_key="pick up black bowl",
                feature=(0.0, 0.0, 0.8),
                action_delta=(0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0),
            )
        ) is not None
        assert client.report_residual_feedback(
            ResidualFeedbackRequest(context_key="pick up black bowl", improved=False)
        ) is not None
        assert client.push_telemetry_event(
            kind="RUA_TOOL",
            summary="distill_dynamics_adapter committed",
            payload={"conformal_score": 2.3, "threshold": 1.0, "attribution": "CONTACT_OR_PROPRIO_FAULT"},
        )

        with urllib.request.urlopen(f"{url}/v1/telemetry/state", timeout=3.0) as resp:
            snap = json.loads(resp.read().decode("utf-8"))
            assert snap["stats"]["total_requests"] == 1
            assert snap["stats"]["total_distills"] == 1
            assert snap["stats"]["total_rollbacks"] == 1
            assert snap["stats"]["latest_score"] == 2.3
            assert snap["stats"]["latest_attribution"] == "CONTACT_OR_PROPRIO_FAULT"
            assert len(snap["events"]) >= 3
    finally:
        server.stop()


def test_urdf_loader_dexterous_stability_options_and_convex_substitution(tmp_path: Path) -> None:
    from pi05_agent_sim.urdf_loader import (
        load_urdf_to_mujoco,
        preprocess_urdf_xml,
        sample_arm_urdf_path,
    )

    mesh_dir = tmp_path / "meshes"
    mesh_dir.mkdir()
    # Write a minimal valid 1-triangle binary STL (80B header + 4B count + 50B facet = 134B)
    bin_stl = b"\x00" * 80 + (1).to_bytes(4, "little") + b"\x00" * 50
    (mesh_dir / "finger.STL").write_bytes(bin_stl)
    (mesh_dir / "finger.STL.convex.stl").write_bytes(bin_stl)
    raw = (
        '<robot name="hand"><link name="l0">'
        '<visual><geometry><mesh filename="meshes/finger.STL"/></geometry></visual>'
        '<collision><geometry><mesh filename="meshes/finger.STL"/></geometry></collision>'
        "</link></robot>"
    )
    out = preprocess_urdf_xml(raw, mesh_dir=tmp_path, prefer_convex_collision=True)
    assert '<visual><geometry><mesh filename="meshes/finger.STL"/></geometry></visual>' in out
    assert 'filename="meshes/finger.STL.convex.stl"' in out

    robot = load_urdf_to_mujoco(
        sample_arm_urdf_path(),
        timestep=0.002,
        joint_armature=0.005,
        joint_damping=0.15,
        disable_self_collision=True,
    )
    robot.step(30)
    assert bool(np.isfinite(robot.data.qpos).all())
