from pathlib import Path

from pi05_agent_runtime.client import RemoteRuntimeClient
from pi05_agent_runtime.protocol import VLAActionRequest
from pi05_agent_runtime.server import RuntimeInferenceServer, StubVLAPolicyBackend
from pi05_agent_sim.urdf_loader import (
    load_urdf_to_mujoco,
    preprocess_urdf_xml,
    sample_arm_urdf_path,
)


def test_runtime_client_server_loopback_and_graceful_offline_handling() -> None:
    server = RuntimeInferenceServer(
        host="127.0.0.1",
        port=0,
        backend=StubVLAPolicyBackend(action_horizon=6),
    )
    base_url = server.start_background()
    try:
        client = RemoteRuntimeClient(base_url, timeout_s=2.0)
        health = client.health()
        assert health is not None
        assert health["status"] == "ok"
        assert health["model"]["backend"] == "stub_vla"

        resp = client.predict_vla_action(
            VLAActionRequest(
                instruction="pick black bowl",
                target_pose_map=(0.28, 0.04, 0.76),
            )
        )
        assert resp.ok
        assert len(resp.action_chunk) == 6
        assert len(resp.action_chunk[0]) == 7
    finally:
        server.stop()

    # After server stops, RemoteRuntimeClient reports unavailable cleanly without crashing
    offline_client = RemoteRuntimeClient(base_url, timeout_s=0.5)
    assert offline_client.health() is None
    offline_resp = offline_client.predict_vla_action(VLAActionRequest(instruction="pick black bowl"))
    assert not offline_resp.ok
    assert "unavailable" in offline_resp.error


def test_urdf_loader_rewrites_package_uri_and_simulates_sample_arm() -> None:
    raw = '<robot name="x"><link name="a"><visual><geometry><mesh filename="package://my_bot/meshes/arm.stl"/></geometry></visual></link></robot>'
    rewritten = preprocess_urdf_xml(raw, package_paths={"my_bot": Path("/opt/my_bot")})
    assert "/opt/my_bot/meshes/arm.stl" in rewritten
    assert "<mujoco>" in rewritten

    robot = load_urdf_to_mujoco(sample_arm_urdf_path(), attach_camera_body="ee_link")
    assert set(robot.joint_names) == {"shoulder_pan", "elbow_pitch", "wrist_pitch", "gripper_slide"}
    assert set(robot.actuator_map.keys()) == set(robot.joint_names)

    robot.set_joint_targets({"shoulder_pan": 0.6, "elbow_pitch": 0.4, "gripper_slide": 0.03})
    robot.step(120)
    pos = robot.get_joint_positions()
    assert abs(pos["shoulder_pan"] - 0.6) < 0.15
    assert abs(pos["elbow_pitch"] - 0.4) < 0.15

    rgb = robot.render_camera(width=160, height=120)
    assert rgb.shape == (120, 160, 3)
    assert rgb.mean() > 5.0
